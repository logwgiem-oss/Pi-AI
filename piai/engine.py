"""PiAI inference adapters. Local inference runs in-process through llama-cpp-python."""
from pathlib import Path
import json
import urllib.error
import urllib.request
from .gguf import validate_gguf
from .hardware import detect_hardware, runtime_plan


class LocalEngine:
    """Own one loaded GGUF model and release it explicitly when finished."""
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.model_path = None

    def is_running(self):
        return self.model is not None

    def stop(self):
        model, self.model = self.model, None
        self.model_path = None
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                close()

    def start(self, model_path):
        """Validate, memory-check, then load a model with adaptive settings."""
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        validate_gguf(model_path)
        if self.model is not None and self.model_path == model_path:
            return
        hardware = detect_hardware()
        model_size_mb = max(1, (model_path.stat().st_size + 999_999) // 1_000_000)
        plan = runtime_plan(hardware["ram_mb"], hardware["available_ram_mb"], model_size_mb, hardware["cpu_count"])
        if not plan["can_load"]:
            raise RuntimeError(plan["reason"])
        self.stop()
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError("Local GGUF inference is not installed on this Raspberry Pi. PiAI's installer no longer compiles it because that can freeze a Pi 3. Switch to Online AI in Settings, or install a compatible ARM runtime separately.") from exc
        try:
            model = Llama(
                model_path=str(model_path), n_ctx=plan["n_ctx"],
                n_threads=plan["n_threads"], n_batch=plan["n_batch"],
                use_mmap=True, use_mlock=False, verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load GGUF model: {exc}") from exc
        self.model, self.model_path = model, model_path

    def chat(self, messages):
        if self.model is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        try:
            result = self.model.create_chat_completion(
                messages=messages,
                temperature=max(0.0, float(self.settings.temperature)),
                max_tokens=max(1, int(self.settings.max_tokens)),
            )
            return result["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise RuntimeError(f"Local generation failed: {exc}") from exc


class OnlineEngine:
    """Hosted chat adapter, kept separate from local inference and the UI."""
    URL = "https://ai-gateway.kilo.ai/api/v1/chat/completions"

    def __init__(self, settings):
        self.settings = settings

    def check_connection(self):
        req = urllib.request.Request(self.URL, method="GET", headers={"User-Agent": "PiAI/0.4"})
        try:
            with urllib.request.urlopen(req, timeout=15):
                return True
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 404, 405):
                return True
            raise RuntimeError(f"Online AI gateway check failed: HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach online AI. Check your internet connection: {exc}") from exc

    def chat(self, messages):
        body = json.dumps({
            "model": self.settings.online_model or "kilo-auto/free",
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(self.URL, data=body, headers={"Content-Type": "application/json", "User-Agent": "PiAI/0.4"})
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 429:
                raise RuntimeError("The free online AI service is busy or its shared rate limit was reached. Try again later.") from exc
            raise RuntimeError(f"Online AI service returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Online AI request failed: {exc}") from exc
