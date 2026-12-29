#!/usr/bin/env bash
# Install PiAI and create both menu and desktop launchers.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3 is required. Install it with: sudo apt install python3 python3-tk"
  exit 1
fi
if ! "$PYTHON" -c 'import tkinter' >/dev/null 2>&1; then
  echo "Tkinter is required. Install it with: sudo apt install python3-tk"
  exit 1
fi

DEST="$HOME/.local/opt/piai"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [[ -z "$DESKTOP_DIR" || ! -d "$DESKTOP_DIR" ]]; then
  DESKTOP_DIR="$HOME/Desktop"
  mkdir -p "$DESKTOP_DIR"
fi

mkdir -p "$DEST/piai" "$DEST/assets" "$BIN" "$APPS" "$ICON_DIR"
cp "$ROOT"/piai/*.py "$DEST/piai/"
if [[ -f "$ROOT/assets/piai.svg" ]]; then
  install -m 0644 "$ROOT/assets/piai.svg" "$ICON_DIR/piai.svg"
  install -m 0644 "$ROOT/assets/piai.svg" "$DEST/assets/piai.svg"
  ICON_NAME="piai"
else
  ICON_NAME="applications-science"
fi

cat > "$BIN/piai" <<EOF
#!/usr/bin/env bash
cd "$DEST"
exec "$PYTHON" -m piai "\$@"
EOF
chmod 0755 "$BIN/piai"

cat > "$APPS/piai.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=PiAI
Comment=Private local AI assistant
Exec=$BIN/piai
Icon=$ICON_NAME
Terminal=false
Categories=Utility;Development;
StartupNotify=true
EOF
chmod 0644 "$APPS/piai.desktop"

# Raspberry Pi OS may require desktop launchers to be marked trusted/executable.
install -m 0755 "$APPS/piai.desktop" "$DESKTOP_DIR/PiAI.desktop"
if command -v gio >/dev/null 2>&1; then
  gio set "$DESKTOP_DIR/PiAI.desktop" metadata::trusted true 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS" >/dev/null 2>&1 || true
fi

echo "PiAI installed. Open it from the Applications menu or double-click $DESKTOP_DIR/PiAI.desktop."
echo "Board support: the desktop app needs Raspberry Pi OS with a graphical desktop and Python 3/Tkinter; AI model speed and compatibility depend on RAM and CPU. Raspberry Pi Pico is not supported."
