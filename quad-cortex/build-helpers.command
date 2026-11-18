#!/bin/zsh
set -eu
source_dir=${0:A:h}
target=${1:-${source_dir:h}/tone-desk/ToneDesk.app/Contents/MacOS}
mkdir -p -- "$target"
staging=$(mktemp -d "$target/.qc-helpers.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
xcrun swiftc -O -parse-as-library -module-cache-path "$staging/module-cache" \
    "$source_dir/cortex_driver.swift" -o "$staging/cortex-driver"
xcrun clang -O2 -fobjc-arc "$source_dir/qc_recall.m" -framework Foundation -framework CoreMIDI \
    -o "$staging/qc-recall"
mv -f -- "$staging/cortex-driver" "$staging/qc-recall" "$target/"
