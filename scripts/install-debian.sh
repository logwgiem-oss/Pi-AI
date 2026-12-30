#!/usr/bin/env bash
# Install PiAI desktop app without compiling the optional local inference runtime.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python 3 is required."; exit 1; }
if command -v apt-get >/dev/null 2>&1; then
  echo "Installing PiAI desktop prerequisites..."
  sudo apt-get install -y python3-tk python3-venv curl
fi
"$PYTHON" -c 'import tkinter' >/dev/null 2>&1 || { echo "Tkinter is missing; install python3-tk."; exit 1; }
DEST="$HOME/.local/opt/piai"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
[[ -n "$DESKTOP_DIR" ]] || DESKTOP_DIR="$HOME/Desktop"
mkdir -p "$DEST/piai" "$DEST/assets" "$BIN" "$APPS" "$ICON_DIR" "$DESKTOP_DIR"
cp "$ROOT"/piai/*.py "$DEST/piai/"
cp "$ROOT/requirements.txt" "$DEST/requirements.txt"
"$PYTHON" -m venv --system-site-packages "$DEST/.venv"
# Local inference is optional. Never compile native AI libraries on the Pi during setup.
# Remove a previously half-installed/broken package so PiAI can start cleanly.
"$DEST/.venv/bin/python" -m pip uninstall -y llama-cpp-python >/dev/null 2>&1 || true
# Install a prebuilt engine matching the OS userspace architecture.
# Releases are produced by .github/workflows/build-arm-engine.yml.
mkdir -p "$DEST/bin"
ARCH="$(uname -m)"
case "$ARCH" in
  armv7l|armv7*) ENGINE_ARCH="armv7" ;;
  aarch64|arm64) ENGINE_ARCH="aarch64" ;;
  *) ENGINE_ARCH="" ;;
esac
if [[ -n "$ENGINE_ARCH" ]] && command -v curl >/dev/null 2>&1; then
  ENGINE_URL="https://github.com/logwgiem-oss/Pi-AI/releases/latest/download/piai-engine-linux-${ENGINE_ARCH}.tar.gz"
  echo "Looking for the prebuilt PiAI engine for ${ENGINE_ARCH}..."
  if curl -fL --connect-timeout 10 --max-time 180 "$ENGINE_URL" -o "$DEST/engine.tar.gz"; then
    tar -xzf "$DEST/engine.tar.gz" -C "$DEST"
    rm -f "$DEST/engine.tar.gz"
    chmod 0755 "$DEST/bin/llama-server"
    echo "Installed the ${ENGINE_ARCH} local engine."
  else
    rm -f "$DEST/engine.tar.gz"
    echo "No published ${ENGINE_ARCH} engine release yet; online mode will still work."
  fi
else
  echo "Unsupported CPU architecture or curl unavailable; online mode will still work."
fi
ICON_NAME="applications-science"
if [[ -f "$ROOT/assets/piai-icon.png" ]]; then
  install -m 0644 "$ROOT/assets/piai-icon.png" "$DEST/assets/piai-icon.png"
  ICON_NAME="$DEST/assets/piai-icon.png"
elif [[ -f "$ROOT/assets/piai-icon.jpg" ]]; then
  install -m 0644 "$ROOT/assets/piai-icon.jpg" "$DEST/assets/piai-icon.jpg"
  ICON_NAME="$DEST/assets/piai-icon.jpg"
elif [[ -f "$ROOT/assets/piai.svg" ]]; then
  install -m 0644 "$ROOT/assets/piai.svg" "$ICON_DIR/piai.svg"
  install -m 0644 "$ROOT/assets/piai.svg" "$DEST/assets/piai.svg"
  ICON_NAME="piai"
fi
cat > "$BIN/piai" <<EOF
#!/usr/bin/env bash
cd "$DEST"
exec "$DEST/.venv/bin/python" -m piai "\$@"
EOF
chmod 0755 "$BIN/piai"
cat > "$APPS/piai.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=PiAI
Comment=Local and online AI assistant
Exec=$BIN/piai
TryExec=$BIN/piai
Path=$DEST
Icon=$ICON_NAME
Terminal=false
Categories=Utility;Development;
StartupNotify=true
EOF
chmod 0644 "$APPS/piai.desktop"
install -m 0755 "$APPS/piai.desktop" "$DESKTOP_DIR/PiAI.desktop"
command -v gio >/dev/null 2>&1 && gio set "$DESKTOP_DIR/PiAI.desktop" metadata::trusted true 2>/dev/null || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" >/dev/null 2>&1 || true
echo "PiAI installed without a native AI build. Online mode is ready; local GGUF inference requires a separately supplied compatible runtime."
