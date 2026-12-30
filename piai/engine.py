"""PiAI inference adapters.

Local inference is provided by PiAI's architecture-specific llama.cpp server
binary. The binary is built in CI, never compiled on the Raspberry Pi.
"""
from pathlib import Path
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request

from .gguf import validate_gguf
from .hardware import detect_hardware, runtime_plan


class LocalEngine:
    """Manage a local llama-server process and its OpenAI-compatible API."""
    def __init__(self, settings):
        self.settings = settings
        self.process = None
        self.model_path = None
        self.port = None

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def _binary(self):
        root = Path(__file__).resolve().parent.parent
        candidates = [
            root / "bin" / "llama-server",
            Path.home() / ".local/opt/piai/bin/llama-server",
            Path("/usr/local/bin/llama-server"),
            Path("/usr/bin/llama-server"),
        ]
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        raise RuntimeError(
            "PiAI's local engine is not installed for this CPU architecture yet. "
            "Re-run the latest PiAI installer when the ARM engine build is available, "
            "or select Online AI in Settings."
        )

    def stop(self):
        process, self.process = self.process, None
        self.model_path = None
        self.port = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def start(self, model_path):
        """Validate model and memory budget, then launch the prebuilt native engine."""
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        validate_gguf(model_path)
        if self.is_running() and self.model_path == model_path:
            return
        hardware = detect_hardware()
        model_size_mb = max(1, (model_path.stat().st_size + 999_999) // 1_000_000)
        plan = runtime_plan(hardware["ram_mb"], hardware["available_ram_mb"], model_size_mb, hardware["cpu_count"])
        if not plan["can_load"]:
            raise RuntimeError(plan["reason"])
        binary = self._binary()
        self.stop()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ.copy()
        lib_dir = binary.parent.parent / "lib"
        if lib_dir.is_dir():
            env["LD_LIBRARY_PATH"] = str(lib_dir) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        command = [
            str(binary), "-m", str(model_path), "-c", str(plan["n_ctx"]),
            "-t", str(plan["n_threads"]), "-b", str(plan["n_batch"]),
            "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        ]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, env=env,
            )
            self.port = port
            self.model_path = model_path
            health = f"http://127.0.0.1:{port}/health"
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError("The local engine stopped while loading the model. Check model size and available memory.")
                try:
                    with urllib.request.urlopen(health, timeout=2):
                        return
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.5)
            raise RuntimeError("The local engine did not finish loading within 3 minutes.")
        except Exception:
            self.stop()
            raise

    def chat(self, messages):
        if not self.is_running() or self.port is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        body = json.dumps({
            "model": "local-model", "messages": messages,
            "temperature": max(0.0, float(self.settings.temperature)),
            "max_tokens": max(1, int(self.settings.max_tokens)),
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body, headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, ValueError) as exc:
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
}
