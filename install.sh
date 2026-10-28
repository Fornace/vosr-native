#!/bin/zsh
# Build vosr-native and install the verified VOSR 2.0 1.4B weights from Cloudflare R2 CDN
# into ~/Models/vosr2-w8a8/ and link ~/Models/vosr2-current/.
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
  caffeinate -i curl -fL --retry 5 -C - -o "$dst" "$url"
  if ! verify_file "$dst" "$exp_bytes" "$b3" "$sha"; then
    echo "digest mismatch for $dst" >&2
    exit 1
  fi
  echo "verified $dst"
}

cd "$HERE"
./build.sh

mkdir -p "$W8A8_DIR"
fetch_verified "$R2_BASE/$W8A8_FILE" "$W8A8_DIR/$W8A8_FILE" "$W8A8_BYTES" "$W8A8_BLAKE3" "$W8A8_SHA256"
curl -fsSL "$R2_BASE/MANIFEST.json" -o "$W8A8_DIR/MANIFEST.json"
curl -fsSL "$R2_BASE/generation.json" -o "$W8A8_DIR/generation.json"

if [[ $WANT_FP16 -eq 1 ]]; then
  mkdir -p "$FP16_DIR"
  fetch_verified "$R2_BASE/$FP16_FILE" "$FP16_DIR/$FP16_FILE" "$FP16_BYTES" "$FP16_BLAKE3" "$FP16_SHA256"
fi

ln -sfn "$HERE/build/vosr-native" "$W8A8_DIR/vosr-native"
ln -sfn "$HERE/build/vosr.metallib" "$W8A8_DIR/vosr.metallib"
# In-process C ABI: the archive plus its Clang module map, so hosts link the installed reference.
ln -sfn "$HERE/build/libvosr.a" "$W8A8_DIR/libvosr.a"
ln -sfn "$HERE/ffi" "$W8A8_DIR/include"
ln -sfn "vosr2-w8a8" "$CURRENT"

echo "installed $CURRENT -> vosr2-w8a8"
echo "run: $CURRENT/vosr-native -i input.jpg -o output.png -u 2"
echo "link: -I $CURRENT/include -L $CURRENT -lvosr  (src/vosr_lib.h, in-process)"
