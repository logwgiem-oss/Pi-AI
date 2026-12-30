"""PiAI's independent GGUF inference entry point.

The application intentionally has no external inference-server adapter.
"""
from pathlib import Path
from .native.tensor_store import TensorStore
from .native.model import build_tokenizer, load_decoder_config, validate_decoder_tensors


class LocalEngine:
    """Own the GGUF model file and native tensor store.

    Transformer generation is deliberately not faked: until the native
    architecture implementation is available, chat reports a clear error.
    """
    def __init__(self, settings=None):
        self.settings = settings
        self.store = None
        self.model_path = None
        self.config = None
        self.tokenizer = None
        self.config = None
        self.tokenizer = None

    def is_running(self):
        return self.store is not None

    def stop(self):
        if self.store is not None:
            self.store.close()
        self.store = None
        self.model_path = None

    def start(self, model_path):
        path = Path(model_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        if self.model_path == path and self.store is not None:
            return
        self.stop()
        store = TensorStore(path)
        try:
            config = load_decoder_config(store.metadata)
            tokenizer = build_tokenizer(store.metadata)
            validate_decoder_tensors(config, store.names())
        except Exception:
            store.close()
            raise
        self.store = store
        self.model_path = path
        self.config = config
        self.tokenizer = tokenizer

    def chat(self, messages):
        if self.store is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        raise RuntimeError(
            "The independent PiAI GGUF reader is loaded, but native transformer "
            "generation is not implemented yet. This model cannot generate replies yet."
        )


class OnlineEngine:
    """Removed: PiAI is offline-only and does not send prompts to cloud services."""
    def __init__(self, settings=None):
        self.settings = settings

    def check_connection(self):
        raise RuntimeError("PiAI no longer provides cloud chat. Use local GGUF inference.")

    def chat(self, messages):
        raise RuntimeError("PiAI no longer provides cloud chat. Use local GGUF inference.")
