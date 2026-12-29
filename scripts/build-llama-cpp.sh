#!/usr/bin/env bash
# Downloads llama.cpp source and builds llama-server for this device.
# Build duration depends on the Pi model, available memory and cooling.
set -euo pipefail
PREFIX="${HOME}/.local/opt/llama.cpp"
command -v git >/dev/null || { echo "Install git first"; exit 1; }
command -v cmake >/dev/null || { echo "Install cmake first"; exit 1; }
command -v c++ >/dev/null || { echo "Install a C++ compiler first"; exit 1; }
if [[ ! -d "$PREFIX/.git" ]]; then
  mkdir -p "$(dirname "$PREFIX")"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$PREFIX"
fi
cmake -S "$PREFIX" -B "$PREFIX/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$PREFIX/build" --config Release --target llama-server -j2
test -x "$PREFIX/build/bin/llama-server"
echo "Installed: $PREFIX/build/bin/llama-server"
