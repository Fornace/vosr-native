#!/usr/bin/env bash
# Builds build/vosr.metallib (shaders/*.metal) and build/vosr-native
# (src/*.cpp, src/*.mm, tools/main.mm).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$ROOT/build"
mkdir -p "$BUILD"

if [ -z "${METAL_STD:-}" ]; then
  if xcrun -sdk macosx metal -std=metal4.1 -x metal -c -o /dev/null /dev/null >/dev/null 2>&1; then
    METAL_STD="metal4.1"
  else
    METAL_STD="metal4.0"
  fi
fi
METAL_FLAGS=(-std="$METAL_STD" -O3 -ffast-math -I "$ROOT/shaders")
CXXFLAGS=(-std=c++17 -O3 -fno-math-errno -Wall -Wextra -Wno-unused-parameter
          -I "$ROOT/src" -I "$ROOT/tools")
OBJCXXFLAGS=("${CXXFLAGS[@]}" -fobjc-arc)
LDFLAGS=(-framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO
         -framework Accelerate -framework CoreFoundation)

# ---- shaders ----
shopt -s nullglob
metals=("$ROOT"/shaders/*.metal)
shopt -u nullglob
if [ ${#metals[@]} -eq 0 ]; then
  echo "build.sh: no shaders/*.metal found" >&2
  exit 1
fi

airs=()
for f in "${metals[@]}"; do
  air="$BUILD/$(basename "${f%.metal}").air"
  xcrun -sdk macosx metal "${METAL_FLAGS[@]}" -c "$f" -o "$air"
  airs+=("$air")
done
xcrun -sdk macosx metallib "${airs[@]}" -o "$BUILD/vosr.metallib"
echo "built $BUILD/vosr.metallib (${#airs[@]} shader modules)"

# ---- host library (src/*.cpp, src/*.mm: the pipeline plus the C ABI in src/vosr_lib.h) ----
objs=()
for f in "$ROOT"/src/*.cpp; do
  o="$BUILD/$(basename "${f%.cpp}").o"
  clang++ "${CXXFLAGS[@]}" -c "$f" -o "$o"
  objs+=("$o")
done
for f in "$ROOT"/src/*.mm; do
  o="$BUILD/$(basename "${f%.mm}").o"
  clang++ "${OBJCXXFLAGS[@]}" -c "$f" -o "$o"
  objs+=("$o")
done
rm -f "$BUILD/libvosr.a"
ar rcs "$BUILD/libvosr.a" "${objs[@]}"
echo "built $BUILD/libvosr.a"

# ---- command line tool: the same objects plus tools/main.mm ----
for f in "$ROOT"/tools/*.mm; do
  o="$BUILD/$(basename "${f%.mm}").o"
  clang++ "${OBJCXXFLAGS[@]}" -c "$f" -o "$o"
  objs+=("$o")
done
clang++ "${objs[@]}" "${LDFLAGS[@]}" -o "$BUILD/vosr-native"
echo "built $BUILD/vosr-native"
