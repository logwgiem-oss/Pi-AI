"""PiAI's independent GGUF inference entry point.

The application intentionally has no external inference-server adapter.
"""
from pathlib import Path
from .native.tensor_store import TensorStore
from .native.model import build_tokenizer, load_decoder_config, validate_decoder_tensors
from .native.transformer import Decoder, greedy_sample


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
        self.decoder = None

    def is_running(self):
        return self.store is not None

    def stop(self):
        if self.store is not None:
            self.store.close()
        self.store = None
        self.model_path = None
        self.config = None
        self.tokenizer = None
        self.decoder = None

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
        try:
            decoder = Decoder(store, config)
        except Exception:
            store.close()
            raise
        self.store = store
        self.model_path = path
        self.config = config
        self.tokenizer = tokenizer
        self.decoder = decoder

    def generate(self, prompt, max_new_tokens=64):
        if self.decoder is None or self.tokenizer is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must contain text.")
        if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512.")
        self.decoder.reset()
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not input_ids:
            raise ValueError("Prompt produced no tokens.")
        if len(input_ids) + max_new_tokens > self.config.context_length:
            input_ids = input_ids[-(self.config.context_length - max_new_tokens):]
        logits = None
        for token_id in input_ids:
            logits = self.decoder.forward(token_id)
        generated = []
        eos = self.tokenizer.eos_id
        for _ in range(max_new_tokens):
            next_id = greedy_sample(logits)
            if eos is not None and next_id == eos:
                break
            generated.append(next_id)
            logits = self.decoder.forward(next_id)
        return self.tokenizer.decode(generated)

    def chat(self, messages):
        if self.store is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Chat requires at least one message.")
        lines = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
                raise ValueError("Chat messages must have system, user, or assistant roles.")
            lines.append(message["role"].capitalize() + ": " + str(message.get("content", "")))
        lines.append("Assistant:")
        return self.generate("\n".join(lines), max_new_tokens=96)


class OnlineEngine:
    """Removed: PiAI is offline-only and does not send prompts to cloud services."""
    def __init__(self, settings=None):
        self.settings = settings

    def check_connection(self):
        raise RuntimeError("PiAI no longer provides cloud chat. Use local GGUF inference.")

    def chat(self, messages):
        raise RuntimeError("PiAI no longer provides cloud chat. Use local GGUF inference.")
