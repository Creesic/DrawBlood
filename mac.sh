#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    echo "DrawBlood Metal tests require Apple silicon." >&2
    exit 1
fi
if [ -z "${DEVELOPER_DIR:-}" ] && ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    for xcode in /Applications/Xcode.app /Applications/Xcode-beta.app; do
        if DEVELOPER_DIR="$xcode/Contents/Developer" xcrun -sdk macosx metal --version >/dev/null 2>&1; then
            export DEVELOPER_DIR="$xcode/Contents/Developer"
            break
        fi
    done
fi
xcrun -sdk macosx metal --version
export XR_WORK_DIR="${DRAWBLOOD_MAC_DIR:-$HOME/Library/Caches/DrawBlood}"
export XR_BUILD_DIR="$XR_WORK_DIR/build" XR_OUT_DIR="$XR_WORK_DIR/out"
export DRAWBLOOD_BGPU="${DRAWBLOOD_BGPU:-$XR_WORK_DIR/bgpu}"
export BLOOD_EXE="${BLOOD_EXE:-$XR_WORK_DIR/toolchain/blood}"
mkdir -p "$XR_BUILD_DIR" "$XR_OUT_DIR"
if [ ! -f "$BLOOD_EXE" ] && [ "$BLOOD_EXE" = "$XR_WORK_DIR/toolchain/blood" ]; then
    version=$(python3 -c 'import json; print(json.load(open("toolchain.lock.json"))["blood"]["version"])')
    digest=$(python3 -c 'import json; print(json.load(open("toolchain.lock.json"))["blood"]["macos_arm64"]["tar_sha256"])')
    pkg=blood-$version-macos-arm64.tar.gz
    tmp=$(mktemp -d "$XR_WORK_DIR/install.XXXXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    curl -fLsS --retry 2 "https://github.com/anomalyco/blood/releases/download/v$version/$pkg" -o "$tmp/$pkg"
    (cd "$tmp" && echo "$digest  $pkg" | shasum -a 256 -c -)
    mkdir "$tmp/toolchain"
    tar -xzf "$tmp/$pkg" -C "$tmp/toolchain"
    test ! -e "$XR_WORK_DIR/toolchain"
    mv "$tmp/toolchain" "$XR_WORK_DIR/toolchain"
fi
python3 -B tools/metal.py "$@"
