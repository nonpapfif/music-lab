#!/bin/zsh
set -eu
tool=${0:A:h}
exec "${tool}/run-python" "${tool}/generate.py" "$@"
