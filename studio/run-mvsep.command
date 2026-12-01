#!/bin/zsh
set -euo pipefail
cd -- "$(dirname -- "$0")"
assets=${MCOPY_ASSETS_ROOT-${STEM_ANALYSIS_ASSETS_ROOT-$PWD}}
python=${MCOPY_PYTHON:-${assets:-.}/environments/musiccopy/bin/python}
if [[ ! -x "$python" ]]; then
  printf 'Music Copy Python is unavailable at %s. Set MCOPY_PYTHON.\n' "$python" >&2
  exit 1
fi
exec "$python" -u -m stem_separation.separation_orchestrator launch \
  --plan config/separation-local-first.json "$@"
