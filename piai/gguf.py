"""Pure-Python GGUF v2/v3 metadata and tensor-directory reader.

This module deliberately reads metadata and tensor descriptors only; tensor payloads
stay on disk so inspecting a multi-gigabyte model does not load it into RAM.
"""
from pathlib import Path
import struct


class GGUFError(ValueError):
    pass


# GGUF metadata value types
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = range(6)
_FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(6, 13)
_FIXED = {
    _UINT8: ("<B", 1), _INT8: ("<b", 1),
    _UINT16: ("<H", 2), _INT16: ("<h", 2),
    _UINT32: ("<I", 4), _INT32: ("<i", 4),
    _FLOAT32: ("<f", 4), _BOOL: ("<?", 1),
    _UINT64: ("<Q", 8), _INT64: ("<q", 8),
    _FLOAT64: ("<d", 8),
}


class _Reader:
    """Bounds-checked reader for GGUF's little-endian binary fields."""
    def __init__(self, stream):
        self.stream = stream

    def read(self, count):
        data = self.stream.read(count)
        if len(data) != count:
            raise GGUFError("GGUF file is truncated.")
        return data

    def number(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        length = self.number("<Q")
        if length > 64 * 1024 * 1024:
            raise GGUFError("GGUF string is unreasonably large.")
        try:
            return self.read(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError("GGUF contains invalid UTF-8 metadata.") from exc

    def value(self, kind, keep_array=True):
        if kind in _FIXED:
            fmt, _ = _FIXED[kind]
            return self.number(fmt)
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            subtype = self.number("<I")
            count = self.number("<Q")
            if count > 20_000_000:
                raise GGUFError("GGUF metadata array is unreasonably large.")
            # Skip large non-token arrays without allocating a huge Python list.
            if not keep_array and subtype in _FIXED:
                byte_count = _FIXED[subtype][1] * count
                current = self.stream.tell()
                self.stream.seek(0, 2)
                end = self.stream.tell()
                if byte_count > end - current:
                    raise GGUFError("GGUF metadata array extends beyond the file.")
                self.stream.seek(current + byte_count)
                return None
            if not keep_array and subtype == _STRING:
                for _ in range(count):
                    self.string()
                return None
            return [self.value(subtype) for _ in range(count)]
        raise GGUFError(f"Unsupported GGUF metadata type: {kind}.")


def read_header(path):
    """Read the fixed GGUF header without loading tensor payloads."""
    path = Path(path)
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            reader = _Reader(stream)
            if reader.read(4) != b"GGUF":
                raise GGUFError("This file is not a GGUF model (missing GGUF header).")
            version = reader.number("<I")
            tensors = reader.number("<Q")
            metadata = reader.number("<Q")
    except OSError as exc:
        raise GGUFError(f"Cannot read model file: {exc}") from exc
    if version not in (2, 3):
        raise GGUFError(f"Unsupported GGUF version: {version}.")
    if tensors == 0 or metadata == 0 or size < 24:
        raise GGUFError("GGUF header is invalid or incomplete.")
    return {"version": version, "tensor_count": tensors,
            "metadata_count": metadata, "size_bytes": size}


def read_metadata(path, include_tokenizer=True):
    """Read metadata, optionally retaining tokenizer arrays for inspection."""
    """Read GGUF metadata; optionally retain tokenizer arrays for inspection."""
    path = Path(path)
    header = read_header(path)
    metadata = {}
    try:
        with path.open("rb") as stream:
            reader = _Reader(stream)
            reader.read(4 + 4 + 8 + 8)
            for _ in range(header["metadata_count"]):
                key = reader.string()
                kind = reader.number("<I")
                keep = include_tokenizer and (
                    key.startswith("tokenizer.") or key in (
                        "general.architecture", "general.name",
                        "general.alignment", "general.file_type"))
                if key in metadata:
                    raise GGUFError(f"Duplicate GGUF metadata key: {key}.")
                metadata[key] = reader.value(kind, keep_array=keep)
    except OSError as exc:
        raise GGUFError(f"Cannot read model metadata: {exc}") from exc
    return metadata


def read_tensor_directory(path):
    """Read tensor descriptors and calculate absolute offsets without loading weights."""
    """Return tensor names, shapes, types and relative data offsets."""
    path = Path(path)
    header = read_header(path)
    tensors = []
    try:
        with path.open("rb") as stream:
            reader = _Reader(stream)
            reader.read(24)
            for _ in range(header["metadata_count"]):
                reader.string()
                kind = reader.number("<I")
                reader.value(kind, keep_array=False)
            for _ in range(header["tensor_count"]):
                name = reader.string()
                dimensions = reader.number("<I")
                if dimensions > 8:
                    raise GGUFError("Tensor has an invalid dimension count.")
                shape = [reader.number("<Q") for _ in range(dimensions)]
                tensor_type = reader.number("<I")
                offset = reader.number("<Q")
                if not name or any(item["name"] == name for item in tensors):
                    raise GGUFError(f"GGUF tensor name is empty or duplicated: {name!r}.")
                if not shape or any(dimension == 0 for dimension in shape):
                    raise GGUFError(f"GGUF tensor {name!r} has an invalid shape.")
                tensors.append({"name": name, "shape": shape,
                                "type": tensor_type, "offset": offset})
            alignment = int(read_metadata(path, False).get("general.alignment", 32))
            if alignment <= 0 or alignment & (alignment - 1):
                alignment = 32
            data_start = (stream.tell() + alignment - 1) // alignment * alignment
    except OSError as exc:
        raise GGUFError(f"Cannot read tensor directory: {exc}") from exc
    previous_end = data_start
    layouts = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),
               6: (32, 22), 7: (32, 24), 8: (32, 34),
               10: (256, 84), 12: (256, 144), 13: (256, 176),\n               14: (256, 210), 30: (1, 2)}
    file_size = path.stat().st_size
    for tensor in sorted(tensors, key=lambda item: item["offset"]):
        if tensor["offset"] % alignment:
            raise GGUFError(f"Tensor {tensor['name']!r} is not aligned to {alignment} bytes.")
        absolute = data_start + tensor["offset"]
        if absolute < data_start or absolute > file_size or absolute < previous_end:
            raise GGUFError(f"Tensor {tensor['name']!r} points outside the file or overlaps another tensor.")
        tensor["file_offset"] = absolute
        layout = layouts.get(tensor["type"])
        if layout:
            elements = 1
            for dimension in tensor["shape"]:
                elements *= dimension
            block, block_bytes = layout
            if elements % block:
                raise GGUFError(f"Tensor {tensor['name']!r} has an invalid element count.")
            payload_size = elements // block * block_bytes
            if payload_size > file_size - absolute:
                raise GGUFError(f"Tensor {tensor['name']!r} payload is truncated.")
            previous_end = absolute + payload_size
        else:
            previous_end = absolute
    return tensors


def inspect_gguf(path):
    """Return a safe, compact description of a GGUF file without loading weights."""
    header = read_header(path)
    metadata = read_metadata(path, include_tokenizer=False)
    tensors = read_tensor_directory(path)
    size = Path(path).stat().st_size
    for tensor in tensors:
        offset = tensor["file_offset"]
        if offset < 0 or offset >= size:
            raise GGUFError(f"Tensor {tensor['name']!r} points outside the GGUF file.")
    return {
        **header,
        "architecture": metadata.get("general.architecture", "unknown"),
        "name": metadata.get("general.name", Path(path).name),
        "file_type": metadata.get("general.file_type"),
        "tensor_names": [item["name"] for item in tensors],
        "tensor_types": sorted({item["type"] for item in tensors}),
    }


def validate_gguf(path):
    """Validate the GGUF header and tensor directory before model selection."""
    info = inspect_gguf(path)
    return {key: info[key] for key in (
        "version", "tensor_count", "metadata_count", "size_bytes"
    )}
