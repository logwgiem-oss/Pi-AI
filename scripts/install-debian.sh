#!/usr/bin/env bash
# Installs PiAI into the current user's local application directory.
# It also creates a desktop-menu entry so normal launching needs no terminal.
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
mkdir -p "$DEST/piai" "$BIN" "$APPS"
cp "$ROOT"/piai/*.py "$DEST/piai/"

# The app can run without a custom image; use the desktop's generic utility icon.
cat > "$BIN/piai" <<EOF
#!/usr/bin/env bash
cd "$DEST"
exec python3 -m piai "\$@"
EOF
chmod +x "$BIN/piai"
cat > "$APPS/piai.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PiAI
Comment=Private local AI assistant
Exec=$BIN/piai
Icon=applications-science
Terminal=false
Categories=Utility;Development;
StartupNotify=true
EOF

echo "Installed. Launch PiAI from the desktop menu or run: $BIN/piai"
