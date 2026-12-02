#!/bin/zsh
set -eu
if [[ ${1:-} == --help ]]; then
    print "Usage: ./build-helpers.command [OUTPUT_DIRECTORY]"
    exit 0
fi
source_dir=${0:a:h}
target=${1:-${source_dir}/.build}
mkdir -p -- "$target"
staging=$(mktemp -d "$target/.qc-helpers.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
xcrun swiftc -O -parse-as-library -module-cache-path "$staging/module-cache" \
    -import-objc-header "$source_dir/qc-midi.h" "$source_dir/cortex-driver.swift" \
    "$source_dir/cortex-driver-cli.swift" "$source_dir/qc-safety.swift" -o "$staging/cortex-driver"
xcrun clang -O2 -fobjc-arc "$source_dir/qc-recall.m" -framework Foundation -framework CoreMIDI \
    -o "$staging/qc-recall"
mv -f -- "$staging/cortex-driver" "$staging/qc-recall" "$target/"
