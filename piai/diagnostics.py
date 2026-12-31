"""Machine-readable diagnostics for PiAI installations."""
import importlib.util
import platform
import struct

from .hardware import detect_hardware
from .native.tensor_store import _TYPES


def collect_diagnostics():
    """Collect safe, local-only runtime facts without opening a GUI or model."""
    hardware = detect_hardware()
    return {
        "application": "PiAI",
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "process_bits": struct.calcsize("P") * 8,
        "machine": platform.machine(),
        "hardware": hardware,
        "tkinter_available": importlib.util.find_spec("tkinter") is not None,
        "inference_engine": "PiAI pure-Python reference engine",
        "decoder_architectures": ["llama", "qwen2", "smollm"],
        "supported_ggml_tensor_type_ids": sorted(_TYPES),
        "note": (
            "GGUF structure support is broader than inference support. A model "
            "also needs a supported decoder architecture, tokenizer and every "
            "tensor type it uses. 32-bit processes have a smaller address space."
        ),
    }
