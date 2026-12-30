"""Detects basic Raspberry Pi/host memory information for model guidance."""

import platform
from pathlib import Path


def detect_hardware():
    try:
        model = Path("/proc/device-tree/model").read_bytes().decode(errors="replace").replace("\\0", "").strip()
    except OSError:
        model = platform.machine()
    try:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemTotal:"))
        ram_mb = int(line.split()[1]) // 1024
    except (OSError, StopIteration, ValueError):
        ram_mb = 0
    return {"model": model or "Unknown device", "ram_mb": ram_mb, "architecture": platform.machine(), "bits": platform.architecture()[0]}


def model_advice(ram_mb):
    if not ram_mb:
        return "RAM could not be detected. Choose a model that comfortably fits available memory."
    if ram_mb < 900:
        return "This device has too little memory for PiAI's local starter model. Use online AI or a more capable Raspberry Pi."
    if ram_mb < 1800:
        return "Recommended: Qwen2.5 0.5B Instruct Q2_K_L. It is a small starter, but 1 GB boards may still run out of memory or be very slow."
    if ram_mb < 3500:
        return "Recommended: Qwen2.5 0.5B Instruct Q2_K_L for a low-memory starting point. Larger models may be slow."
    if ram_mb < 7000:
        return "Recommended: start with Qwen2.5 0.5B Instruct Q2_K_L; a larger quantised model may also fit."
    return "Recommended: start with a small quantised model; larger models may fit depending on context size and available memory."
