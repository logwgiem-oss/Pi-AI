"""Build llama.cpp locally with low memory use on Raspberry Pi."""
import shutil
import subprocess
from pathlib import Path

REPO = "https://github.com/ggml-org/llama.cpp.git"


def install_engine(target=None):
    target = Path(target or Path.home() / ".local/opt/llama.cpp").expanduser()
    log = Path.home() / ".local/share/piai/llama-build.log"
    missing = [tool for tool in ("git", "cmake", "c++") if not shutil.which(tool)]
    if missing:
        raise RuntimeError(
            "Missing build tools: " + ", ".join(missing)
            + ". Install them with: sudo apt install git cmake build-essential"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)

    def run(args):
        with log.open("a", encoding="utf-8") as output:
            output.write("\n$ " + " ".join(map(str, args)) + "\n")
            output.flush()
            result = subprocess.run(
                list(map(str, args)), stdout=output, stderr=subprocess.STDOUT,
                text=True, check=False
            )
        if result.returncode:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-24:]
            raise RuntimeError(
                "llama.cpp setup failed. Last build messages:\n"
                + "\n".join(tail)
                + f"\nFull log: {log}"
            )

    if not (target / ".git").exists():
        run(["git", "clone", "--depth", "1", REPO, target])
    run([
        "cmake", "-S", target, "-B", target / "build",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG",
    ])
    # A single compiler process is important on 1 GB Raspberry Pi boards.
    run([
        "cmake", "--build", target / "build", "--config", "Release",
        "--target", "llama-server", "-j1",
    ])
    binary = target / "build/bin/llama-server"
    if not binary.is_file():
        raise RuntimeError(f"Build finished but llama-server was not found. Log: {log}")
    return binary
