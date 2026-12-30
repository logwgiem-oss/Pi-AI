#!/usr/bin/env bash
# Download and install PiAI's prebuilt llama.cpp runtime for this OS architecture.
set -euo pipefail
OWNER_REPO="logwgiem-oss/Pi-AI"
case "$(uname -m)" in
  aarch64|arm64) ARCH="arm64" ;;
  armv7l|armv6l) ARCH="armv7" ;;
  *)
    echo "Unsupported CPU architecture for PiAI local runtime: $(uname -m)" >&2
    exit 1
    ;;
esac
API="https://api.github.com/repos/$OWNER_REPO/releases/latest"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
command -v curl >/dev/null || { echo "curl is required to download the PiAI runtime." >&2; exit 1; }
URL="$(curl -fsSL "$API" | python3 -c 'import json,sys; d=json.load(sys.stdin); name="piai-llama-server-linux-"+sys.argv[1]+".tar.gz"; print(next((a["browser_download_url"] for a in d.get("assets",[]) if a["name"]==name),""))' "$ARCH")"
if [[ -z "$URL" ]]; then
  echo "No published PiAI runtime is available for $ARCH yet." >&2
  echo "Run the 'Build Raspberry Pi runtimes' workflow in GitHub Actions, then retry." >&2
  exit 1
fi
curl -fL --retry 3 "$URL" -o "$TMP/runtime.tar.gz"
DEST="$HOME/.local/opt/piai/runtime"
mkdir -p "$DEST"
tar -xzf "$TMP/runtime.tar.gz" -C "$DEST"
chmod 0755 "$DEST/llama-server"
echo "PiAI local runtime installed at $DEST/llama-server"
