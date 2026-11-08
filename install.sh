#!/bin/zsh
# Build vosr-native and install the verified VOSR 2.0 1.4B weights from Cloudflare R2 CDN
# into ~/Models/vosr2-w8a8/, publish copies of the runtime and this checkout's generation.json
# there, and link ~/Models/vosr2-current/.
# Usage: ./install.sh [--fp16]
set -euo pipefail

HERE=${0:A:h}
R2_BASE="https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/vosr2-20261027"
W8A8_DIR="$HOME/Models/vosr2-w8a8"
FP16_DIR="$HOME/Models/vosr2-fp16"
CURRENT="$HOME/Models/vosr2-current"

W8A8_FILE="vosr2_w8a8_convrot.safetensors"
W8A8_BYTES=1792492044
W8A8_BLAKE3="0e96c9808482d48b14ed87b988a7cc40f60bbb51721acae1dca9851e98c092a0"
W8A8_SHA256="cfb8aa9791d830dc94da96b62ffd4634430fb0021f74811020e6cef23cb3a6fb"

FP16_FILE="vosr2_fp16.safetensors"
FP16_BYTES=3385844236
FP16_BLAKE3="b4841ea9535d2260f3a794cb8b6d29ed014b13dd9ad66cd3c618c80d62d495ee"
FP16_SHA256="0df8f4008afe731d2dcc4417a100c2176b268529b02e6165b5297d441881695d"

WANT_FP16=0
for arg in "$@"; do
  case "$arg" in
    --fp16|--all) WANT_FP16=1 ;;
    *) echo "usage: $0 [--fp16]" >&2; exit 2 ;;
  esac
done

verify_file() {
  local fpath="$1" exp_bytes="$2" b3="$3" sha="$4"
  [[ -f "$fpath" ]] || return 1
  local sz=$(stat -f%z "$fpath")
  [[ "$sz" == "$exp_bytes" ]] || return 1
  if command -v b3sum >/dev/null 2>&1; then
    [[ "$(b3sum --no-names "$fpath")" == "$b3" ]]
  else
    [[ "$(shasum -a 256 "$fpath" | awk '{print $1}')" == "$sha" ]]
  fi
}

fetch_verified() {
  local url="$1" dst="$2" exp_bytes="$3" b3="$4" sha="$5"
  mkdir -p "${dst:h}"
  if verify_file "$dst" "$exp_bytes" "$b3" "$sha"; then
    echo "verified existing $dst"
    return 0
  fi
  if [[ -f "$dst" ]] && (( $(stat -f%z "$dst") >= exp_bytes )); then
    rm -f "$dst"
  fi
  echo "downloading $url -> $dst ..."
  # A stalled transfer (under 1 kB/s for 60 s) is aborted and retried, resuming the partial file.
  caffeinate -i curl -fL --retry 5 --speed-limit 1024 --speed-time 60 -C - -o "$dst" "$url"
  if ! verify_file "$dst" "$exp_bytes" "$b3" "$sha"; then
    echo "digest mismatch for $dst" >&2
    exit 1
  fi
  echo "verified $dst"
}

# Each published file is replaced by rename, so a running consumer never reads a partial file.
publish() { cp "$1" "$2.partial" && mv -f "$2.partial" "$2"; }

cd "$HERE"
./build.sh

mkdir -p "$W8A8_DIR"
fetch_verified "$R2_BASE/$W8A8_FILE" "$W8A8_DIR/$W8A8_FILE" "$W8A8_BYTES" "$W8A8_BLAKE3" "$W8A8_SHA256"
curl -fsSL "$R2_BASE/MANIFEST.json" -o "$W8A8_DIR/MANIFEST.json"
# The recipe is the producer's generation.json from this checkout (R2 carries the same card).
publish "$HERE/generation.json" "$W8A8_DIR/generation.json"

if [[ $WANT_FP16 -eq 1 ]]; then
  mkdir -p "$FP16_DIR"
  fetch_verified "$R2_BASE/$FP16_FILE" "$FP16_DIR/$FP16_FILE" "$FP16_BYTES" "$FP16_BLAKE3" "$FP16_SHA256"
fi

# Publish copies, never links into this checkout: a later rebuild or branch switch here must not
# change what consumers of the installed reference run.
publish "$HERE/build/vosr-native" "$W8A8_DIR/vosr-native"
publish "$HERE/build/vosr.metallib" "$W8A8_DIR/vosr.metallib"
# In-process C ABI: the archive plus its header and Clang module map, so hosts link the reference.
publish "$HERE/build/libvosr.a" "$W8A8_DIR/libvosr.a"
rm -rf "$W8A8_DIR/include.partial"; mkdir "$W8A8_DIR/include.partial"
cp "$HERE"/ffi/module.modulemap "$HERE"/ffi/vosr_lib.h "$W8A8_DIR/include.partial/"
rm -rf "$W8A8_DIR/include"; mv "$W8A8_DIR/include.partial" "$W8A8_DIR/include"
# release.json: source revision and BLAKE3 of each published runtime file, hashed once here.
if command -v b3sum >/dev/null 2>&1; then
  commit=$(git -C "$HERE" rev-parse HEAD)
  dirty=$([[ -n $(git -C "$HERE" status --porcelain -- src shaders tools ffi build.sh generation.json) ]] && echo 1 || echo 0)
  (cd "$W8A8_DIR" && b3sum vosr-native vosr.metallib libvosr.a include/module.modulemap include/vosr_lib.h generation.json |
    python3 -I -c 'import json, os, sys
commit, dirty = sys.argv[1], sys.argv[2] == "1"
files = []
for line in sys.stdin:
    digest, path = line.split(None, 1); path = path.strip()
    files.append({"path": path, "bytes": os.path.getsize(path), "blake3": "blake3:" + digest})
json.dump({"repository": "matchbox::github/Fornace/vosr-native", "commit": commit, "dirty": dirty,
           "weights": "MANIFEST.json files.w8a8", "files": files}, sys.stdout, indent=2)
print()' "$commit" "$dirty" > release.json.partial)
  mv -f "$W8A8_DIR/release.json.partial" "$W8A8_DIR/release.json"
fi
ln -sfn "vosr2-w8a8" "$CURRENT"

echo "installed $CURRENT -> vosr2-w8a8"
echo "run: $CURRENT/vosr-native -i input.jpg -o output.png -u 2"
echo "link: -I $CURRENT/include -L $CURRENT -lvosr  (src/vosr_lib.h, in-process)"
