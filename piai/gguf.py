"""GGUF model file validation and metadata reading."""
from pathlib import Path
import struct


class GGUFError(ValueError):
    pass


def read_header(path):
    """Read the fixed GGUF header without loading the model into RAM."""
    path = Path(path)
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            magic = stream.read(4)
            if magic != b"GGUF":
                raise GGUFError("This file is not a GGUF model (missing GGUF header).")
            raw = stream.read(20)
            if len(raw) != 12:
                raise GGUFError("GGUF file is incomplete: header is truncated.")
            version, tensors, metadata = struct.unpack("<IQQ", raw)
    except OSError as exc:
        raise GGUFError(f"Cannot read model file: {exc}") from exc
    if version not in (2, 3):
        raise GGUFError(f"Unsupported GGUF version: {version}.")
    if tensors == 0 or metadata == 0:
        raise GGUFError("GGUF header is invalid or incomplete.")
    if size < 28:
        raise GGUFError("GGUF file is too small to contain a model.")
    return {"version": version, "tensor_count": tensors,
            "metadata_count": metadata, "size_bytes": size}


def validate_gguf(path):
    return read_header(path)
