"""PiAI inference interfaces.

Local inference is intentionally in-process. No external server or runtime is
launched. The built-in GGUF execution engine is not complete yet.
"""
from pathlib import Path
import json
import urllib.error
import urllib.request
from .gguf import validate_gguf


class LocalEngine:
    """Reserved interface for PiAI's future in-process GGUF engine."""

    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def is_running(self):
        return False

    def stop(self):
        self.model = None

    def start(self, model_path):
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        validate_gguf(model_path)
        raise RuntimeError(
            "This GGUF file is valid, but PiAI's built-in inference engine "
            "is still under development. No external runtime will be used."
        )

    def chat(self, messages):
        raise RuntimeError(
            "Local text generation is not available yet. PiAI's built-in "
            "GGUF inference engine is still under development."
        )


class OnlineEngine:
    """Keyless hosted inference through Kilo's anonymous free-model route."""
    URL = "https://ai-gateway.kilo.ai/api/v1/chat/completions"

    def __init__(self, settings):
        self.settings = settings

    def check_connection(self):
        """Verify the hosted gateway is reachable without sending a prompt."""
        req = urllib.request.Request(self.URL, method="GET", headers={"User-Agent": "PiAI/0.3"})
        try:
            with urllib.request.urlopen(req, timeout=15):
                return True
        except urllib.error.HTTPError as exc:
            # A 401/404/405 response still proves the host is reachable.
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
        req = urllib.request.Request(
            self.URL, data=body,
            headers={"Content-Type": "application/json", "User-Agent": "PiAI/0.3"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 429:
                raise RuntimeError("The free online AI service is busy or its shared rate limit was reached. Wait a little and try again.") from exc
            raise RuntimeError(f"Online AI service returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Online AI request failed: {exc}") from exc
