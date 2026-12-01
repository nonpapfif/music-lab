#!/bin/zsh
set -euo pipefail
cd -- "$(dirname -- "$0")"
python=${MCOPY_PYTHON:-${MCOPY_ASSETS_ROOT:-$PWD}/environments/musiccopy/bin/python}
if [[ ! -x "$python" ]]; then
  printf 'Music Copy Python is unavailable at %s. Set MCOPY_PYTHON.\n' "$python" >&2
  exit 1
fi
exec "$python" -P -u "$PWD/stem_separation/runtime.py" separation_orchestrator launch \
  --plan config/separation-local-first.json "$@"
