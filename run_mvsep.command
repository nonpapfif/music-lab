#!/bin/zsh
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec .venv/bin/python -u scripts/separation_orchestrator.py launch \
  --plan config/separation-local-first.json
