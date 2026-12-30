#!/usr/bin/env bash
# Install PiAI and register a menu item plus a desktop shortcut.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3 is missing. Install python3, then run this installer again."
  exit 1
fi
# Install the compiler tools PiAI uses to prepare its local GGUF runner automatically.
if ! command -v git >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1 || ! command -v c++ >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
    echo "Installing PiAI local runtime prerequisites..."
    sudo apt-get update
    sudo apt-get install -y git cmake build-essential
  else
    echo "PiAI needs git, cmake and a C++ compiler to prepare its local GGUF runner."
    exit 1
  fi
fi

if ! "$PYTHON" -c 'import tkinter' >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
    echo "Installing the missing Tkinter desktop component..."
    sudo apt-get update
    sudo apt-get install -y python3-tk
  else
    echo "Tkinter is missing. Install python3-tk and run this installer again."
    exit 1
  fi
fi

DEST="$HOME/.local/opt/piai"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [[ -z "$DESKTOP_DIR" ]]; then DESKTOP_DIR="$HOME/Desktop"; fi
mkdir -p "$DEST/piai" "$DEST/assets" "$BIN" "$APPS" "$ICON_DIR" "$DESKTOP_DIR"
cp "$ROOT"/piai/*.py "$DEST/piai/"

ICON_NAME="applications-science"
if [[ -f "$ROOT/assets/piai.svg" ]]; then
  install -m 0644 "$ROOT/assets/piai.svg" "$ICON_DIR/piai.svg"
  install -m 0644 "$ROOT/assets/piai.svg" "$DEST/assets/piai.svg"
  ICON_NAME="piai"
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
TryExec=$BIN/piai
Path=$DEST
Icon=$ICON_NAME
Terminal=false
Categories=Utility;Development;
StartupNotify=true
EOF
chmod 0644 "$APPS/piai.desktop"
install -m 0755 "$APPS/piai.desktop" "$DESKTOP_DIR/PiAI.desktop"

if command -v gio >/dev/null 2>&1; then
  gio set "$DESKTOP_DIR/PiAI.desktop" metadata::trusted true 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f "$HOME/.local/share/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "PiAI installed: Applications menu and $DESKTOP_DIR/PiAI.desktop"
echo "Requires Raspberry Pi OS Desktop. Model speed and size depend on CPU and RAM; Pico is unsupported."
