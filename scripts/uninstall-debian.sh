#!/usr/bin/env bash
# Removes the desktop launcher and installed application files.
# User chats, settings and model files are kept unless --purge is supplied.
set -euo pipefail
rm -rf "$HOME/.local/opt/piai"
rm -f "$HOME/.local/bin/piai" "$HOME/.local/share/applications/piai.desktop"
if [[ "${1:-}" == "--purge" ]]; then
  rm -rf "$HOME/.local/share/piai" "$HOME/PiAI"
  echo "App and user data removed."
else
  echo "App removed. Chats, settings and models were preserved."
fi
