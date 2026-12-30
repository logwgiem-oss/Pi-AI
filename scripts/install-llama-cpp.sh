#!/usr/bin/env bash
# Build the CPU-only llama.cpp server for the OS currently running on this Pi.
# Build on the target device so ARMv7 and ARM64 get the correct executable.
set -euo pipefail
DEST="$HOME/.local/opt/piai/llama.cpp"
JOBS="${PIAI_BUILD_JOBS:-1}"
if ! command -v cmake >/dev/null || ! command -v git >/dev/null || ! command -v c++ >/dev/null; then
  echo "Install build tools first: sudo apt update && sudo apt install -y git cmake build-essential"
  exit 1
fi
mkdir -p "$(dirname "$DEST")"
if [[ -d "$DEST/.git" ]]; then
  git -C "$DEST" fetch --depth 1 origin
  git -C "$DEST" checkout --detach FETCH_HEAD
else
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$DEST"
fi
cmake -S "$DEST" -B "$DEST/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF
cmake --build "$DEST/build" --target llama-server --parallel "$JOBS"
test -x "$DEST/build/bin/llama-server"
echo "Installed llama.cpp for $(uname -m) at $DEST/build/bin/llama-server"
echo "PiAI will use it automatically. Start PiAI and load your GGUF model."
