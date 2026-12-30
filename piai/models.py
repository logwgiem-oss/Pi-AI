"""Imports and downloads GGUF model files into PiAI's model directory."""

from pathlib import Path
import urllib.request
import threading
from .paths import MODEL_DIR, ensure_directories
from .gguf import validate_gguf


PI3_MODEL_URL = "https://huggingface.co/lmstudio-community/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
PI3_MODEL_NAME = "SmolLM2-135M-Instruct-Q4_K_M.gguf"
STANDARD_MODEL_URL = "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q2_K_L.gguf"
STANDARD_MODEL_NAME = "Qwen2.5-0.5B-Instruct-Q2_K_L.gguf"


def recommended_model(ram_mb):
    """Choose a starter model based on detected physical RAM."""
    if ram_mb and ram_mb < 1800:
        return {
            "name": PI3_MODEL_NAME,
            "url": PI3_MODEL_URL,
            "label": "SmolLM2 135M Instruct Q4_K_M",
            "size_mb": 105,
            "reason": "Tiny 135M model for 1 GB Raspberry Pi boards; answers are less capable, but memory demand is much lower.",
        }
    return {
        "name": STANDARD_MODEL_NAME,
        "url": STANDARD_MODEL_URL,
        "label": "Qwen2.5 0.5B Instruct Q2_K_L",
        "size_mb": 339,
        "reason": "Small 0.5B starter model for devices with more memory.",
    }


class ModelManager:
    """Manage validated GGUF files in PiAI's per-user model directory."""
    def __init__(self):
        ensure_directories()
        self.directory = MODEL_DIR
        self._download_lock = threading.Lock()

    def download_starter(self, progress=None, ram_mb=None):
        """Download the hardware-matched starter model."""
        if ram_mb is None:
            from .hardware import detect_hardware
            ram_mb = detect_hardware()["ram_mb"]
        choice = recommended_model(ram_mb)
        return self.download(choice["url"], progress=progress)

    def list_models(self):
        return sorted(self.directory.glob("*.gguf"), key=lambda path: path.name.lower())

    def import_model(self, source):
        """Validate a selected GGUF before copying it into the model library."""
        source = Path(source).expanduser()
        if not source.is_file() or source.suffix.lower() != ".gguf":
            raise ValueError("Choose an existing .gguf model file.")
        validate_gguf(source)
        target = self.directory / source.name
        if source.resolve() != target.resolve():
            import shutil
            shutil.copy2(source, target)
        return target

    def download(self, url, progress=None):
        """Download safely to a unique temporary file, validate, then publish."""
        if not url.startswith("https://") or not url.lower().split("?")[0].endswith(".gguf"):
            raise ValueError("Use a direct HTTPS URL ending in .gguf.")
        name = Path(url.split("?")[0]).name
        if not name or name in (".", ".."):
            raise ValueError("Could not determine model filename.")
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / name

        # A unique temporary filename prevents two UI download actions from
        # deleting or validating each other's in-progress file.
        with self._download_lock:
            partial = self.directory / (name + f".{threading.get_ident()}.part")
            request = urllib.request.Request(url, headers={"User-Agent": "PiAI/0.3"})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    total = int(response.headers.get("Content-Length", 0))
                    done = 0
                    with partial.open("wb") as out:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            done += len(chunk)
                            if progress:
                                progress(done, total)
                        out.flush()
                if not partial.is_file():
                    raise OSError(f"Download did not create its temporary file: {partial}")
                validate_gguf(partial)
                partial.replace(target)
                return target
            except Exception:
                partial.unlink(missing_ok=True)
                raise
