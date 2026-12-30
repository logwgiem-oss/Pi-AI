#!/usr/bin/env bash
# Install the existing upstream llama.cpp ARM64 release. No compilation is performed.
set -euo pipefail

MACHINE="$(uname -m)"
BITS="$(getconf LONG_BIT 2>/dev/null || true)"
if [[ "$BITS" == "64" && ( "$MACHINE" == "aarch64" || "$MACHINE" == "arm64" ) ]]; then
  ASSET_PATTERN='^llama-.*-bin-ubuntu-arm64\.tar\.gz$'
elif [[ "$BITS" == "32" && ( "$MACHINE" == "armv7l" || "$MACHINE" == "aarch64" || "$MACHINE" == "arm64" ) ]]; then
  echo "No compatible prebuilt ARMv7/32-bit ARM llama-server package is currently published in the upstream llama.cpp releases." >&2
  echo "PiAI will remain installed and its online mode will work, but local inference cannot be installed on this 32-bit OS without a compatible prebuilt runtime." >&2
  exit 2
else
  echo "Unsupported CPU/userspace architecture for this PiAI runtime installer: machine=$MACHINE, userspace=${BITS:-unknown}-bit" >&2
  exit 2
fi

for tool in curl python3 tar find getconf; do
  command -v "$tool" >/dev/null 2>&1 || { echo "$tool is required." >&2; exit 1; }
done

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
API="https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
URL="$(curl -fsSL "$API" | python3 -c '
import json, re, sys
release = json.load(sys.stdin)
pattern = re.compile(sys.argv[1])
assets = [a for a in release.get("assets", []) if pattern.match(a.get("name", ""))]
if assets:
    print(assets[0]["browser_download_url"])
' "$ASSET_PATTERN")"

if [[ -z "$URL" ]]; then
  echo "The latest upstream llama.cpp release has no matching prebuilt ARM64 Ubuntu archive." >&2
  exit 1
fi

curl -fL --retry 3 --connect-timeout 20 "$URL" -o "$TMP/runtime.tar.gz"
mkdir "$TMP/unpacked"
tar -xzf "$TMP/runtime.tar.gz" -C "$TMP/unpacked"
SERVER="$(find "$TMP/unpacked" -type f -name llama-server -perm /111 -print -quit)"
if [[ -z "$SERVER" ]]; then
  echo "The upstream archive did not contain an executable llama-server." >&2
  exit 1
fi

DEST="$HOME/.local/opt/piai/runtime"
PARENT="$(dirname "$DEST")"
mkdir -p "$PARENT"
NEW="$PARENT/runtime.new.$$"
OLD="$PARENT/runtime.old.$$"
rm -rf "$NEW" "$OLD"
mkdir "$NEW"
cp "$SERVER" "$NEW/llama-server"
# Keep shared libraries from the upstream bundle beside the executable.
find "$TMP/unpacked" -type f \( -name 'lib*.so' -o -name 'lib*.so.*' \) -exec cp -P -t "$NEW" {} +
chmod 0755 "$NEW/llama-server"
"$NEW/llama-server" --version >/dev/null 2>&1 || {
  echo "The downloaded upstream llama-server cannot run on this OS (possibly an incompatible system library)." >&2
  rm -rf "$NEW"
  exit 1
}

if [[ -d "$DEST" ]]; then mv "$DEST" "$OLD"; fi
if mv "$NEW" "$DEST"; then
  rm -rf "$OLD"
else
  [[ ! -d "$OLD" ]] || mv "$OLD" "$DEST"
  exit 1
fi
echo "Upstream llama.cpp ARM64 runtime installed at $DEST/llama-server"
