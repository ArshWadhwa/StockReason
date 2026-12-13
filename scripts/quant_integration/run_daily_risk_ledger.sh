#!/bin/sh
set -eu
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
: "${STOCKREASON_RISK_INPUTS:?Set STOCKREASON_RISK_INPUTS to the verified private artifact directory}"
output=${STOCKREASON_RISK_LEDGER:-"$repo/data/refresh/risk_ledger"}
mkdir -p "$output"
cd "$repo"
# Keep the current run and one previous log. The ledger has a separate write lock.
log="$output/daily.log"
rotation="$output/.rotate-log"
if mkdir "$rotation" 2>/dev/null; then
    if [ -f "$log" ] && [ "$(wc -c < "$log")" -ge 1048576 ]; then
        mv -f "$log" "$log.1"
    fi
    rmdir "$rotation"
fi
exec "$repo/.venv/bin/python" -B scripts/quant_integration/daily_risk_ledger.py \
    --output "$output" --private-inputs "$STOCKREASON_RISK_INPUTS" >> "$log" 2>&1
