#!/usr/bin/env bash
# Install PiAI desktop app and its in-process GGUF inference dependency.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python 3 is required."; exit 1; }
if command -v apt-get >/dev/null 2>&1; then
  echo "Installing build prerequisites for the local inference library..."
  sudo apt-get update
  sudo apt-get install -y python3-tk python3-venv python3-dev build-essential cmake pkg-config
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
echo "Installing llama-cpp-python from source for this Raspberry Pi's system libraries..."
# Binary wheels may require a newer glibc than Raspberry Pi OS provides.
# Remove any incompatible wheel, then compile against the Pi's own libc.
"$DEST/.venv/bin/python" -m pip uninstall -y llama-cpp-python >/dev/null 2>&1 || true
"$DEST/.venv/bin/python" -m pip install --upgrade pip wheel
CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_OPENMP=ON" "$DEST/.venv/bin/python" -m pip install --no-binary=llama-cpp-python -r "$DEST/requirements.txt"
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
echo "PiAI installed. First local model load may take time; Pi 3 generation can be slow."
