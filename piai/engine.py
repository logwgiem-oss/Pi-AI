"""Optimised local GGUF inference using llama.cpp through llama-cpp-python.

PiAI keeps its own desktop UI, model library and conversation history. The
actual transformer execution is delegated to llama.cpp's native ARM kernels.
"""
from pathlib import Path
import os
import threading


class LocalEngine:
    """Manage a native llama.cpp model instance for local GGUF chat."""

    def __init__(self, settings=None):
        self.settings = settings
        self.model = None
        self.model_path = None
        self._lock = threading.RLock()

    def is_running(self):
        with self._lock:
            return self.model is not None

    def stop(self):
        with self._lock:
            # Releasing the Llama instance releases its mmap and native context.
            self.model = None
            self.model_path = None

    def start(self, model_path):
        path = Path(model_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        with self._lock:
            if self.model_path == path and self.model is not None:
                return
            self.stop()
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                raise RuntimeError(
                    "The optimised llama.cpp runtime is not installed. "
                    "Run scripts/install-debian.sh again with an internet "
                    "connection so PiAI can install its ARM inference backend."
                ) from exc

            # Keep the context conservative for low-memory Raspberry Pi boards.
            # llama.cpp chooses architecture-specific CPU kernels at runtime.
            cpu_count = os.cpu_count() or 2
            threads = max(1, cpu_count - 1)
            context = int(os.environ.get("PIAI_CONTEXT_SIZE", "1024"))
            batch = int(os.environ.get("PIAI_BATCH_SIZE", "64"))
            try:
                model = Llama(
                    model_path=str(path),
                    n_ctx=max(256, context),
                    n_batch=max(1, min(batch, context)),
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_gpu_layers=0,
                    use_mmap=True,
                    use_mlock=False,
                    verbose=False,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"llama.cpp could not load {path.name}: {exc}"
                ) from exc
            self.model = model
            self.model_path = path

    def generate(self, prompt, max_new_tokens=64, stop_token_ids=None):
        with self._lock:
            if self.model is None:
                raise RuntimeError("Load a GGUF model before starting a local chat.")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Prompt must contain text.")
            if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
                raise ValueError("max_new_tokens must be between 1 and 512.")
            result = self.model.create_completion(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=0.0,
                stop=None,
            )
            return result["choices"][0]["text"]

    def chat(self, messages, max_new_tokens=96):
        with self._lock:
            if self.model is None:
                raise RuntimeError("Load a GGUF model before starting a local chat.")
            if not isinstance(messages, list) or not messages:
                raise ValueError("Chat requires at least one message.")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in ("system", "user", "assistant")
                    or not isinstance(message.get("content", ""), str)
                ):
                    raise ValueError(
                        "Chat messages must have system, user, or assistant text content."
                    )
            result = self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
            )
            return result["choices"][0]["message"].get("content", "").strip()
