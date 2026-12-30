"""Hardware and memory-aware runtime planning for Raspberry Pi and Linux hosts."""
import os
import platform
from pathlib import Path


def _meminfo():
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(rest.strip().split()[0]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return values


def detect_hardware():
    """Return best-effort device, architecture, and RAM information."""
    try:
        model = Path("/proc/device-tree/model").read_bytes().decode(errors="replace").replace("\\x00", "").strip()
    except OSError:
        model = platform.machine()
    memory = _meminfo()
    return {
        "model": model or "Unknown device",
        "ram_mb": memory.get("MemTotal", 0),
        "available_ram_mb": memory.get("MemAvailable", 0),
        "architecture": platform.machine(),
        "bits": platform.architecture()[0],
        "cpu_count": os.cpu_count() or 1,
    }


def runtime_plan(ram_mb, available_mb, model_size_mb, cpu_count=1):
    """Choose conservative local inference settings or explain why not to load."""
    if available_mb <= 0:
        available_mb = ram_mb
    if available_mb <= 0:
        return {"can_load": False, "reason": "Available memory could not be detected. Check system memory and choose a smaller local model."}
    # Small 100-150 MB models can run with a smaller context on a 1 GB Pi.
    # Keep a minimum reserve, but do not impose the old 700 MB floor on them.
    if model_size_mb <= 150:
        required_mb = max(420, int(model_size_mb * 1.6) + 180)
    else:
        required_mb = max(700, int(model_size_mb * 1.6) + 350)
    if available_mb < required_mb:
        return {"can_load": False, "reason": f"Not enough currently available memory for a cautious load (about {required_mb} MB suggested; {available_mb} MB available). Close other applications or choose a smaller local GGUF model."}
    if available_mb < 900:
        n_ctx = 128
    elif available_mb < 1400:
        n_ctx = 256
    elif available_mb < 2400:
        n_ctx = 512
    else:
        n_ctx = 1024
    return {
        "can_load": True,
        "n_ctx": n_ctx,
        "n_threads": max(1, min(4, int(cpu_count or 1))),
        "n_batch": 8 if available_mb < 900 else (16 if available_mb < 1800 else 32),
        "reason": f"Conservative local settings selected using {available_mb} MB currently available RAM.",
    }


def model_advice(ram_mb):
    if not ram_mb:
        return "RAM could not be detected. Choose a model that comfortably fits available memory."
    if ram_mb < 900:
        return "This device has very limited RAM for local inference. A very small local model may still be impractical; use a device with more memory for local inference."
    if ram_mb < 1800:
        return "Recommended: SmolLM2 135M Instruct Q4_K_M (about 105 MB). Designed as the low-memory option for 1 GB boards; responses will be limited and slow."
    if ram_mb < 3500:
        return "Recommended: Qwen2.5 0.5B Instruct Q2_K_L as a low-memory starting point. Larger models may be slow."
    if ram_mb < 7000:
        return "Start with Qwen2.5 0.5B Instruct Q2_K_L; a larger quantised model may fit depending on available memory."
    return "Start with a small quantised local model; larger models may fit depending on context size and available memory."
