#!/usr/bin/env bash
# Installs PiAI into the current user's local application directory.
# It creates a desktop-menu entry with PiAI's own icon and launches a normal window.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Fail early with a clear message if Tkinter is missing.
if ! python3 -c 'import tkinter' >/dev/null 2>&1; then
  echo "Tkinter missing. Install it with: sudo apt install python3-tk"
  exit 1
fi

DEST="$HOME/.local/opt/piai"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
mkdir -p "$DEST/piai" "$BIN" "$APPS" "$ICON_DIR" "$DEST/assets"
cp "$ROOT"/piai/*.py "$DEST/piai/"

# Install the scalable PiAI icon in the user's icon theme.
if [[ -f "$ROOT/assets/piai.svg" ]]; then
  install -m 0644 "$ROOT/assets/piai.svg" "$ICON_DIR/piai.svg"
  ICON_NAME="piai"
else
  echo "Warning: assets/piai.svg not found; using the generic app icon."
  ICON_NAME="applications-science"
fi

# Create a launcher so the app can be opened from the desktop menu.
cat > "$BIN/piai" <<EOF
#!/usr/bin/env bash
cd "$DEST"
exec python3 -m piai "\$@"
EOF
chmod +x "$BIN/piai"

# Terminal=false gives PiAI its own desktop window instead of a terminal window.
cat > "$APPS/piai.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PiAI
Comment=Private local AI assistant
Exec=$BIN/piai
Icon=$ICON_NAME
Terminal=false
Categories=Utility;Development;
StartupNotify=true
EOF

echo "Installed. Launch PiAI from the desktop menu or run: $BIN/piai"
