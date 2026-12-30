"""Starts llama.cpp locally and sends chat requests to its OpenAI-compatible API."""

import json
import shutil
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path
from .gguf import validate_gguf


class LocalEngine:
    """Controls a llama.cpp server bound to loopback only."""
    def __init__(self, settings):
        self.settings = settings
        self.process = None
        self.model = None
        self.lock = threading.RLock()

    def _binary(self):
        value = self.settings.server_path
        found = shutil.which(value) if "/" not in value else (value if Path(value).is_file() else None)
        if not found:
            bundled = Path(__file__).resolve().parent.parent / "bin" / "llama-server"
            if bundled.is_file():
                found = str(bundled)
        if not found:
            raise RuntimeError("No local inference runner is bundled or configured. PiAI will not download or build llama.cpp. A compatible prebuilt llama-server must be supplied by the PiAI package before local GGUF chat can run.")
        return found

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        with self.lock:
            proc = self.process
            self.process = None
            self.model = None
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)

    def start(self, model_path):
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        validate_gguf(model_path)
        with self.lock:
            if self.is_running() and self.model == model_path:
                return
            self.stop()
            cmd = [self._binary(), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(self.settings.port), "-c", str(self.settings.context_size)]
            if self.settings.threads > 0:
                cmd += ["-t", str(self.settings.threads)]
            self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.model = model_path
        health = f"http://127.0.0.1:{self.settings.port}/health"
        for _ in range(180):
            if self.process.poll() is not None:
                self.stop()
                raise RuntimeError("llama-server exited while loading. The model may be too large or incompatible with this Pi.")
            try:
                with urllib.request.urlopen(health, timeout=1) as response:
                    if response.status == 200:
                        return
            except Exception:
                time.sleep(1)
        self.stop()
        raise RuntimeError("Model did not finish loading within 3 minutes. Try a smaller model or lower context size.")

    def chat(self, messages):
        url = f"http://127.0.0.1:{self.settings.port}/v1/chat/completions"
        body = json.dumps({"messages": messages, "temperature": self.settings.temperature, "max_tokens": self.settings.max_tokens, "stream": False}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as response:
                data = json.loads(response.read())
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Local AI request failed: {exc}") from exc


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
