"""Memory-conscious GGUF tensor access for PiAI's native engine."""
from __future__ import annotations

import mmap
from pathlib import Path

from ..gguf import read_tensor_directory, read_metadata
from .kernels import (KernelError, decode_q4_0, decode_q4_1, decode_q5_0,
                      decode_q5_1, decode_q8_0, decode_q4_k, decode_q2_k)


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
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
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

    def values(self, name):
        """Decode supported tensor types to Python floats (large allocations possible)."""
        item = self.descriptor(name)
        count = 1
        for dimension in item["shape"]:
            count *= dimension
        payload = self.raw_bytes(name)
        tensor_type = item["type"]
        block, _, decoder = _TYPES[tensor_type]
        if decoder is not None:
            return decoder(payload, count)
        if tensor_type == 0:
            import struct
            return list(struct.unpack("<" + "f" * count, payload))
        if tensor_type == 1:
            import struct
            return list(struct.unpack("<" + "e" * count, payload))
        raise KernelError(f"Unsupported tensor type {tensor_type}.")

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
        """Apply a GGUF linear weight [input, output] to an input vector.

        GGML stores the input dimension first, so each output channel is
        one contiguous input-width row in the decoded tensor payload.
        """
        from .kernels import matvec
        item = self.descriptor(name)
        shape = item["shape"]
        if len(shape) != 2:
            raise KernelError(f"Linear tensor {name} must have rank two.")
        input_width, output_width = shape
        if len(vector) != input_width:
            raise KernelError(
                f"Linear tensor {name} expects {input_width} inputs; got {len(vector)}."
            )
        weights = self.values(name)
        return matvec(weights, vector, output_width, input_width)
