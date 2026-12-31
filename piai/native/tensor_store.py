"""Memory-conscious GGUF tensor access for PiAI's native engine."""
from __future__ import annotations

import mmap
from pathlib import Path

from ..gguf import read_tensor_directory, read_metadata
from .kernels import (KernelError, decode_q4_0, decode_q4_1, decode_q5_0,
                      decode_q5_1, decode_q8_0, decode_q4_k, decode_q2_k,
                      decode_q5_k, decode_q6_k)


# GGML tensor type -> (block element count, bytes per block, decoder)
_TYPES = {
    0: (1, 4, None),       # F32
    1: (1, 2, None),       # F16
    2: (32, 18, decode_q4_0),
    3: (32, 20, decode_q4_1),
    6: (32, 22, decode_q5_0),
    7: (32, 24, decode_q5_1),
    8: (32, 34, decode_q8_0),
    10: (256, 84, decode_q2_k),
    12: (256, 144, decode_q4_k),
    13: (256, 176, decode_q5_k),
    14: (256, 210, decode_q6_k),
    30: (1, 2, "bf16"),     # BF16
}


class TensorStore:
    """Read individual tensor payloads from a GGUF file using read-only mmap.

    Only requested tensors are copied/decoded. This avoids reading a whole
    multi-gigabyte model into RAM during model inspection.
    """
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.metadata = read_metadata(self.path)
        self.tensors = {item["name"]: item for item in read_tensor_directory(self.path)}
        self._file = self.path.open("rb")
        try:
            size = self.path.stat().st_size
            if size <= 0:
                raise ValueError("GGUF file is empty.")
            self._map = mmap.mmap(
                self._file.fileno(), 0, access=mmap.ACCESS_READ
            )
        except (OSError, OverflowError, ValueError) as exc:
            self._file.close()
            detail = (
                " On 32-bit Python, large GGUF files can exceed the process "
                "address space; try a smaller model or a 64-bit OS."
            )
            raise KernelError(
                f"Cannot memory-map GGUF file ({self.path.stat().st_size} bytes): "
                f"{exc}.{detail}"
            ) from exc
        self._closed = False

    def close(self):
        if not self._closed:
            self._map.close()
            self._file.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def names(self):
        return tuple(self.tensors)

    def descriptor(self, name):
        try:
            return dict(self.tensors[name])
        except KeyError as exc:
            raise KeyError(f"GGUF tensor not found: {name}") from exc

    def raw_bytes(self, name):
        if self._closed:
            raise RuntimeError("TensorStore is closed.")
        item = self.descriptor(name)
        count = 1
        for dimension in item["shape"]:
            count *= dimension
        tensor_type = item["type"]
        if tensor_type not in _TYPES:
            raise KernelError(f"Unsupported GGML tensor type {tensor_type} for {name}.")
        block, block_bytes, _ = _TYPES[tensor_type]
        if count % block:
            raise KernelError(f"Tensor {name} has an invalid element count for type {tensor_type}.")
        length = (count // block) * block_bytes
        start = item["file_offset"]
        end = start + length
        if start < 0 or end > len(self._map):
            raise KernelError(f"Tensor {name} points outside the GGUF file.")
        return self._map[start:end]

    def _element_count(self, item):
        count = 1
        for dimension in item["shape"]:
            count *= dimension
        return count

    def _decode_slice(self, item, start, count):
        """Decode only a contiguous element range from a tensor payload."""
        from .kernels import KernelError
        import struct
        total = self._element_count(item)
        if start < 0 or count < 0 or start + count > total:
            raise KernelError("Tensor slice is outside the tensor bounds.")
        tensor_type = item["type"]
        if tensor_type not in _TYPES:
            raise KernelError(f"Unsupported GGML tensor type {tensor_type}.")
        block, block_bytes, decoder = _TYPES[tensor_type]
        if start % block or count % block:
            raise KernelError("Quantized tensor slices must align to quantization blocks.")
        payload = self.raw_bytes(item["name"])
        byte_start = (start // block) * block_bytes
        byte_end = ((start + count) // block) * block_bytes
        data = payload[byte_start:byte_end]
        if decoder == "bf16":
            result = []
            for offset in range(0, len(data), 2):
                bits = struct.unpack_from("<H", data, offset)[0]
                result.append(struct.unpack("<f", struct.pack("<I", bits << 16))[0])
            return result
        if decoder is not None:
            return decoder(data, count)
        fmt = "f" if tensor_type == 0 else "e"
        return list(struct.unpack("<" + fmt * count, data))

    def values(self, name):
        """Decode a complete tensor; callers should prefer slice_values/linear."""
        item = self.descriptor(name)
        return self._decode_slice(item, 0, self._element_count(item))

    def slice_values(self, name, start, count):
        """Decode a contiguous range without materializing the full tensor."""
        item = self.descriptor(name)
        return self._decode_slice(item, start, count)

    def summary(self):
        return {
            "path": str(self.path),
            "architecture": self.metadata.get("general.architecture", "unknown"),
            "tensor_count": len(self.tensors),
            "tensor_types": sorted({item["type"] for item in self.tensors.values()}),
        }

    def vector(self, name):
        """Return a one-dimensional tensor after validating its rank."""
        item = self.descriptor(name)
        if len(item["shape"]) != 1:
            raise KernelError(f"Tensor {name} is not a vector.")
        return self.values(name)

    def linear(self, name, vector):
        """Apply [input, output] GGUF weights one output row at a time.

        GGML stores ne[0] (the input width) contiguously. Quantized blocks
        are decoded only for the current output channel, bounding temporary
        memory to one row instead of the complete model matrix.
        """
        import math
        from .kernels import KernelError
        item = self.descriptor(name)
        shape = item["shape"]
        if len(shape) != 2:
            raise KernelError(f"Linear tensor {name} must have rank two.")
        input_width, output_width = shape
        if len(vector) != input_width:
            raise KernelError(
                f"Linear tensor {name} expects {input_width} inputs; got {len(vector)}."
            )
        # Use PiAI's optional compiled C kernel for common GGUF tensor
        # formats. Unsupported formats retain the independent Python path.
        try:
            from . import _cpu
        except ImportError:
            _cpu = None
        if _cpu is not None and item["type"] in (0, 1, 2, 3, 6, 7, 8, 10, 12, 13, 14, 30):
            try:
                return _cpu.linear(
                    self.raw_bytes(name), vector, output_width, input_width,
                    item["type"],
                )
            except (ValueError, BufferError):
                # Keep the reference implementation as a correctness fallback.
                pass
        result = []
        for row in range(output_width):
            weights = self.slice_values(name, row * input_width, input_width)
            result.append(math.fsum(float(a) * float(b)
                                    for a, b in zip(weights, vector)))
        return result
