#!/usr/bin/env bash
set -euo pipefail
PREFIX="${HOME}/.local/opt/llama.cpp"
LOG="${HOME}/.local/share/piai/llama-build.log"
for tool in git cmake c++; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. Install with: sudo apt install git cmake build-essential"; exit 1; }
done
mkdir -p "$(dirname "$PREFIX")" "$(dirname "$LOG")"
if [[ ! -d "$PREFIX/.git" ]]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$PREFIX"; fi
{
  cmake -S "$PREFIX" -B "$PREFIX/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
  cmake --build "$PREFIX/build" --config Release --target llama-server -j1
  test -x "$PREFIX/build/bin/llama-server"
} >"$LOG" 2>&1 || {
  echo "llama.cpp build failed. Last messages:"
  tail -n 24 "$LOG"
  echo "Full log: $LOG"
  exit 1
}
echo "Installed: $PREFIX/build/bin/llama-server"
