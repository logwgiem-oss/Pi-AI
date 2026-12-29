#!/usr/bin/env bash
# Build llama.cpp conservatively for memory-limited Raspberry Pi boards.
set -euo pipefail
PREFIX="${HOME}/.local/opt/llama.cpp"
LOG="${HOME}/.local/share/piai/llama-build.log"
command -v git >/dev/null || { echo "Install git first"; exit 1; }
command -v cmake >/dev/null || { echo "Install cmake first"; exit 1; }
command -v c++ >/dev/null || { echo "Install a C++ compiler first"; exit 1; }
mkdir -p "$(dirname "$PREFIX")" "$(dirname "$LOG")"
if [[ ! -d "$PREFIX/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$PREFIX"
fi
{
  cmake -S "$PREFIX" -B "$PREFIX/build" -DCMAKE_BUILD_TYPE=Release
  # One compiler job reduces peak RAM use on Raspberry Pi boards.
  cmake --build "$PREFIX/build" --config Release --target llama-server -j1
  test -x "$PREFIX/build/bin/llama-server"
} >"$LOG" 2>&1 || {
  echo "llama.cpp build failed. Last build messages:"
  tail -n 35 "$LOG"
  echo "Full log: $LOG"
  exit 1
}
echo "Installed: $PREFIX/build/bin/llama-server"
