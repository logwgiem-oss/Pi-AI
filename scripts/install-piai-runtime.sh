#!/usr/bin/env bash
# Install PiAI's prebuilt llama.cpp runtime without compiling on the Raspberry Pi.
set -euo pipefail

OWNER_REPO="logwgiem-oss/Pi-AI"
MACHINE="$(uname -m)"
case "$MACHINE" in
  aarch64|arm64) ARCH="arm64" ;;
  armv7l) ARCH="armv7" ;;
  *)
    echo "Unsupported CPU architecture for PiAI local runtime: $MACHINE" >&2
    echo "PiAI supports 32-bit ARMv7 and 64-bit ARM64 runtime packages." >&2
    exit 1
    ;;
esac

command -v curl >/dev/null 2>&1 || { echo "curl is required." >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is required." >&2; exit 1; }
command -v tar >/dev/null 2>&1 || { echo "tar is required." >&2; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
ASSET="piai-llama-server-linux-$ARCH.tar.gz"
API="https://api.github.com/repos/$OWNER_REPO/releases/latest"

URL="$(curl -fsSL "$API" | python3 -c '
import json, sys
data = json.load(sys.stdin)
name = sys.argv[1]
print(next((a["browser_download_url"] for a in data.get("assets", []) if a["name"] == name), ""))
' "$ASSET")"

if [[ -z "$URL" ]]; then
  echo "No published PiAI runtime is available for $ARCH." >&2
  echo "The GitHub Actions runtime build must complete and publish its release first." >&2
  exit 1
fi

curl -fL --retry 3 --connect-timeout 20 "$URL" -o "$TMP/runtime.tar.gz"
mkdir "$TMP/unpacked"
tar -xzf "$TMP/runtime.tar.gz" -C "$TMP/unpacked"
if [[ ! -s "$TMP/unpacked/llama-server" ]]; then
  echo "Downloaded runtime archive does not contain llama-server." >&2
  exit 1
fi
chmod 0755 "$TMP/unpacked/llama-server"

DEST="$HOME/.local/opt/piai/runtime"
mkdir -p "$(dirname "$DEST")"
NEW="$HOME/.local/opt/piai/runtime.new.$$"
rm -rf "$NEW"
mv "$TMP/unpacked" "$NEW"
if [[ -d "$DEST" ]]; then
  OLD="$HOME/.local/opt/piai/runtime.old.$$"
  mv "$DEST" "$OLD"
  if mv "$NEW" "$DEST"; then
    rm -rf "$OLD"
  else
    mv "$OLD" "$DEST"
    exit 1
  fi
else
  mv "$NEW" "$DEST"
fi

"$DEST/llama-server" --version >/dev/null 2>&1 || {
  echo "Installed llama-server failed its startup/version check." >&2
  exit 1
}
echo "PiAI $ARCH runtime installed at $DEST/llama-server"
