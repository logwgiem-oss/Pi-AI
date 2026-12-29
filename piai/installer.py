"""Optional helper that builds llama.cpp for the current Raspberry Pi architecture."""

import shutil
import subprocess
from pathlib import Path

REPO = "https://github.com/ggml-org/llama.cpp.git"


def install_engine(target=None):
    target = Path(target or Path.home() / ".local/opt/llama.cpp").expanduser()
    missing = [tool for tool in ("git", "cmake", "c++") if not shutil.which(tool)]
    if missing:
        raise RuntimeError("Missing build tools: " + ", ".join(missing) + ". Install git, cmake and a C++ compiler first.")
    if not (target / ".git").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(target)], check=True)
    subprocess.run(["cmake", "-S", str(target), "-B", str(target / "build"), "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(target / "build"), "--config", "Release", "--target", "llama-server", "-j", "2"], check=True)
    binary = target / "build/bin/llama-server"
    if not binary.is_file():
        raise RuntimeError("Build finished but llama-server binary was not found.")
    return binary
