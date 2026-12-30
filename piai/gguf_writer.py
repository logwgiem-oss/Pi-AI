"""Native GGUF v2/v3 writer for PiAI.

The writer serializes metadata and already-encoded tensor payloads. It does not
silently quantize floating-point weights: quantization must be performed by an
explicit encoder and supplied as the matching GGML tensor type and bytes.
"""
from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Mapping

from .gguf import GGUFError


# GGML tensor type -> (elements per block, bytes per block).
_TENSOR_LAYOUTS = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    10: (256, 84),   # Q2_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    30: (1, 2),      # BF16
}


# GGUF metadata value type IDs.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = range(6)
_FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(6, 13)


def _pack_string(value: str) -> bytes:
    if not isinstance(value, str):
        raise GGUFError("GGUF metadata keys and string values must be text.")
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata_scalar(value):
    if isinstance(value, bool):
        return _BOOL, struct.pack("<?", value)
    if isinstance(value, str):
        return _STRING, _pack_string(value)
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return _UINT32, struct.pack("<I", value)
        if -0x80000000 <= value < 0:
            return _INT32, struct.pack("<i", value)
        if 0 <= value <= 0xFFFFFFFFFFFFFFFF:
            return _UINT64, struct.pack("<Q", value)
        if -0x8000000000000000 <= value < 0:
            return _INT64, struct.pack("<q", value)
        raise GGUFError("GGUF metadata integer is outside the 64-bit range.")
    if isinstance(value, float):
        return _FLOAT64, struct.pack("<d", value)
    raise GGUFError(f"Unsupported GGUF metadata value: {type(value).__name__}.")


def _pack_metadata_value(value) -> tuple[int, bytes]:
    if not isinstance(value, (list, tuple)):
        return _metadata_scalar(value)
    if not value:
        raise GGUFError("Empty metadata arrays need an explicit element type and are not supported.")
    kinds_and_payloads = [_metadata_scalar(item) for item in value]
    subtype = kinds_and_payloads[0][0]
    if any(kind != subtype for kind, _ in kinds_and_payloads):
        raise GGUFError("GGUF metadata arrays must contain one consistent scalar type.")
    payload = struct.pack("<IQ", subtype, len(value))
    payload += b"".join(item for _, item in kinds_and_payloads)
    return _ARRAY, payload


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def write_gguf(path, metadata: Mapping, tensors: Mapping, *, version: int = 3) -> Path:
    """Write a GGUF file from metadata and encoded tensor payloads.

    Each tensor is a mapping with shape, type and data fields. Data must already
    contain the exact little-endian GGML payload for its declared tensor type.
    Tensor offsets and the data section are aligned automatically.
    """
    destination = Path(path).expanduser()
    if version not in (2, 3):
        raise GGUFError("PiAI's GGUF writer supports versions 2 and 3.")
    if not isinstance(metadata, Mapping) or not isinstance(tensors, Mapping):
        raise GGUFError("Metadata and tensors must be mappings.")
    if not metadata or not tensors:
        raise GGUFError("A GGUF file must contain metadata and at least one tensor.")

    normalized_metadata = dict(metadata)
    alignment = normalized_metadata.setdefault("general.alignment", 32)
    if (isinstance(alignment, bool) or not isinstance(alignment, int)
            or alignment <= 0 or alignment & (alignment - 1)):
        raise GGUFError("general.alignment must be a positive power of two.")

    metadata_bytes = bytearray()
    for key, value in normalized_metadata.items():
        if not isinstance(key, str) or not key:
            raise GGUFError("GGUF metadata keys must be non-empty strings.")
        kind, payload = _pack_metadata_value(value)
        metadata_bytes += _pack_string(key)
        metadata_bytes += struct.pack("<I", kind)
        metadata_bytes += payload

    descriptors = []
    payloads = []
    relative_offset = 0
    for name, tensor in tensors.items():
        if not isinstance(name, str) or not name:
            raise GGUFError("GGUF tensor names must be non-empty strings.")
        if not isinstance(tensor, Mapping):
            raise GGUFError(f"Tensor {name!r} must provide shape, type and data.")
        shape = tensor.get("shape")
        tensor_type = tensor.get("type")
        raw = tensor.get("data")
        if (not isinstance(shape, (list, tuple)) or not shape or len(shape) > 8
                or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)):
            raise GGUFError(f"Tensor {name!r} has an invalid shape.")
        if isinstance(tensor_type, bool) or not isinstance(tensor_type, int):
            raise GGUFError(f"Tensor {name!r} has an invalid GGML type.")
        if tensor_type not in _TENSOR_LAYOUTS:
            raise GGUFError(f"Unsupported GGML tensor type {tensor_type} for {name!r}.")
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise GGUFError(f"Tensor {name!r} data must be bytes-like.")
        raw = bytes(raw)
        elements = 1
        for dimension in shape:
            elements *= dimension
        block_elements, block_bytes = _TENSOR_LAYOUTS[tensor_type]
        if elements % block_elements:
            raise GGUFError(
                f"Tensor {name!r} element count is not divisible by its GGML block size."
            )
        expected_bytes = (elements // block_elements) * block_bytes
        if len(raw) != expected_bytes:
            raise GGUFError(
                f"Tensor {name!r} has {len(raw)} payload bytes; expected {expected_bytes}."
            )
        relative_offset = _align(relative_offset, alignment)
        descriptors.append(
            _pack_string(name)
            + struct.pack("<I", len(shape))
            + struct.pack("<" + "Q" * len(shape), *shape)
            + struct.pack("<IQ", tensor_type, relative_offset)
        )
        payloads.append((relative_offset, raw))
        relative_offset += len(raw)

    header_and_directory = bytearray(b"GGUF")
    header_and_directory += struct.pack("<IQQ", version, len(descriptors),
                                        len(normalized_metadata))
    header_and_directory += metadata_bytes
    header_and_directory += b"".join(descriptors)
    data_start = _align(len(header_and_directory), alignment)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent,
            prefix=destination.name + ".", suffix=".tmp", delete=False
        ) as stream:
            temp_name = stream.name
            stream.write(header_and_directory)
            stream.write(b"\\0" * (data_start - len(header_and_directory)))
            cursor = 0
            for offset, raw in payloads:
                if offset < cursor:
                    raise GGUFError("Internal tensor offset ordering error.")
                stream.write(b"\\0" * (offset - cursor))
                stream.write(raw)
                cursor = offset + len(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
    except OSError as exc:
        if temp_name:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
        raise GGUFError(f"Could not write GGUF file: {exc}") from exc
    return destination
