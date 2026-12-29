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
    if ram_mb < 1500:
        return "This Pi has very limited RAM. The app can run, but local language-model inference is unlikely to be practical."
    if ram_mb < 3500:
        return "Start with a very small quantised model. Keep memory available for Raspberry Pi OS."
    if ram_mb < 7000:
        return "Try a small quantised model first. Larger models may be slow or run out of memory."
    return "Small-to-medium quantised models may work; actual speed depends on CPU, model and context size."
