"""Starts llama.cpp locally and sends chat requests to its OpenAI-compatible API."""

import json
import shutil
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path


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
            raise RuntimeError("llama-server is not installed or its path is incorrect. Use Setup Engine in PiAI or set its path in Settings.")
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
    """Calls hosted chat models through Hugging Face's OpenAI-compatible router."""
    URL = "https://router.huggingface.co/v1/chat/completions"

    def __init__(self, settings):
        self.settings = settings

    def chat(self, messages):
        token = self.settings.hf_token.strip()
        if not token:
            raise RuntimeError("Online AI needs a Hugging Face access token. Open Menu → Settings and add your token.")
        body = json.dumps({
            "model": self.settings.online_model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.URL, data=body,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:700]
            raise RuntimeError(f"Online AI service returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Online AI request failed: {exc}") from exc
