#!/bin/zsh
set -eu
tool_dir=${0:A:h}
exec "${tool_dir}/run-python" "${tool_dir}/generate.py" "$@"
