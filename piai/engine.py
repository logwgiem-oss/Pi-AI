"""PiAI inference adapters. Local GGUF inference uses llama.cpp behind PiAI's own UI."""
from pathlib import Path
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from .gguf import validate_gguf
from .hardware import detect_hardware, runtime_plan


class LocalEngine:
    """Manage a private localhost llama-server process for PiAI's chat UI."""
    def __init__(self, settings):
        self.settings = settings
        self.process = None
        self.model_path = None
        self.base_url = None

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def _server_binary(self):
        candidates = [
            os.environ.get("PIAI_LLAMA_SERVER", ""),
            str(Path.home() / ".local/opt/piai/runtime/llama-server"),
            str(Path.home() / ".local/opt/piai/llama.cpp/build/bin/llama-server"),
            str(Path.home() / ".local/bin/llama-server"),
            "/usr/local/bin/llama-server",
            "/usr/bin/llama-server",
            shutil.which("llama-server") or "",
        ]
        for candidate in candidates:
            if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
                return candidate
        raise RuntimeError(
            "The llama.cpp server runtime is not installed. PiAI's chat interface is ready, "
            "but local inference needs the llama-server executable. Install a build compatible "
            "with this OS architecture; 32-bit ARMv7 and 64-bit ARM64 binaries are not interchangeable."
        )

    @staticmethod
    def _free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def stop(self):
        process, self.process = self.process, None
        self.model_path = None
        self.base_url = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def start(self, model_path):
        """Start llama-server privately and wait until the model is ready."""
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        validate_gguf(model_path)
        if self.is_running() and self.model_path == model_path:
            return
        self.stop()
        binary = self._server_binary()
        hardware = detect_hardware()
        model_size_mb = max(1, (model_path.stat().st_size + 999_999) // 1_000_000)
        plan = runtime_plan(hardware["ram_mb"], hardware["available_ram_mb"], model_size_mb, hardware["cpu_count"])
        if not plan["can_load"]:
            raise RuntimeError(plan["reason"])
        port = self._free_port()
        self.base_url = f"http://127.0.0.1:{port}"
        command = [
            binary, "--model", str(model_path), "--host", "127.0.0.1",
            "--port", str(port), "--ctx-size", str(plan["n_ctx"]),
            "--threads", str(plan["n_threads"]), "--batch-size", str(plan["n_batch"]),
            "--no-webui",
        ]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, text=True,
            )
        except OSError as exc:
            self.stop()
            raise RuntimeError(f"Could not start llama.cpp: {exc}") from exc
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                exit_code = self.process.returncode
                self.stop()
                raise RuntimeError(
                    f"llama.cpp exited while loading the model (exit code {exit_code}). "
                    "Check that the GGUF model is compatible and that enough memory is available."
                )
            try:
                req = urllib.request.Request(self.base_url + "/health")
                with urllib.request.urlopen(req, timeout=2) as response:
                    if response.status == 200:
                        self.model_path = model_path
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.5)
        self.stop()
        raise RuntimeError("llama.cpp did not become ready within 120 seconds. The model may be too large for available memory.")

    def chat(self, messages):
        if not self.is_running() or not self.base_url:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        body = json.dumps({
            "messages": messages,
            "temperature": max(0.0, float(self.settings.temperature)),
            "max_tokens": max(1, int(self.settings.max_tokens)),
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Local llama.cpp generation failed: {exc}") from exc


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
