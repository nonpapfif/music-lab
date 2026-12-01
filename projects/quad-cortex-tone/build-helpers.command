#!/bin/zsh
set -eu
source_dir=${0:a:h}
target=${1:-${source_dir}/.build}
mkdir -p -- "$target"
staging=$(mktemp -d "$target/.qc-helpers.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
driver_flags=()
# ToneDesk uses a separate local setup template and model-list interaction.
if [[ -f "$source_dir/qc_setup.json" ]]; then
    driver_flags=(-D TONEDESK_CATEGORY_CENTER)
fi
xcrun swiftc -O -parse-as-library -module-cache-path "$staging/module-cache" \
    "${driver_flags[@]}" "$source_dir/cortex-driver.swift" -o "$staging/cortex-driver"
xcrun clang -O2 -fobjc-arc "$source_dir/qc-recall.m" -framework Foundation -framework CoreMIDI \
    -o "$staging/qc-recall"
mv -f -- "$staging/cortex-driver" "$staging/qc-recall" "$target/"
