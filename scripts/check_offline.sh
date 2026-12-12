#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
trap 'rm -rf "$MPLCONFIGDIR"' EXIT
unset HF_TOKEN
"${STOCKREASON_PYTHON:-.venv/bin/python}" -m pytest -q -p no:cacheprovider
frontend/node_modules/.bin/tsc -p frontend/tsconfig.app.json --noEmit --incremental false
if test -x frontend/node_modules/.bin/oxlint; then
    (cd frontend && node_modules/.bin/oxlint)
fi
