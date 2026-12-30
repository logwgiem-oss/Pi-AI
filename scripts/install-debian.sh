#!/usr/bin/env bash
# Install PiAI and build its local llama.cpp runtime as part of the same setup.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python 3 is required."; exit 1; }
if command -v apt-get >/dev/null 2>&1; then
  echo "Installing PiAI and local inference build prerequisites..."
  sudo apt-get update
  sudo apt-get install -y python3-tk python3-venv curl git cmake build-essential
fi
"$PYTHON" -c 'import tkinter' >/dev/null 2>&1 || { echo "Tkinter is missing; install python3-tk."; exit 1; }
DEST="$HOME/.local/opt/piai"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
[[ -n "$DESKTOP_DIR" ]] || DESKTOP_DIR="$HOME/Desktop"
mkdir -p "$DEST" "$BIN" "$APPS" "$ICON_DIR" "$DESKTOP_DIR"
# Copy the complete Python package, including native helpers and subpackages.
rm -rf "$DEST/piai"
mkdir -p "$DEST/piai"
cp -a "$ROOT/piai/." "$DEST/piai/"
cp "$ROOT/requirements.txt" "$DEST/requirements.txt"
"$PYTHON" -m venv --system-site-packages "$DEST/.venv"
# No Python inference package is required; PiAI talks to its own local backend adapter.
"$DEST/.venv/bin/python" -m pip uninstall -y llama-cpp-python >/dev/null 2>&1 || true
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

echo
echo "Building PiAI's local inference component for $(uname -m)."
echo "This is part of PiAI installation; it does not install another chat application."
echo "The build can take a long time and may need more memory than a 1 GB Pi 3 has."
if ! PIAI_BUILD_JOBS="${PIAI_BUILD_JOBS:-1}" bash "$ROOT/scripts/install-llama-cpp.sh"; then
  echo
  echo "PiAI desktop was installed, but its local inference build did not complete."
  echo "Re-run: bash '$ROOT/scripts/install-llama-cpp.sh'"
  echo "The PiAI chat interface remains the only chat application."
fi
echo
echo "PiAI installation finished. Launch PiAI from the desktop menu or run: $BIN/piai"
