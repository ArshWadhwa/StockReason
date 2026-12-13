# Automatic local refresh

Run `.venv/bin/python main.py` from the project root. The API serves the saved snapshot while its worker checks for a completed provider session. It checks at startup and at 22:30 IST on weekdays. If a ranking for that date has yet to be published, it checks again at 23:15 IST. The process must stay running. The provider's completed trading date determines whether a download is needed. Startup can catch up on sessions the process missed while stopped.

Run `.venv/bin/python main.py --offline` to serve saved data with automatic downloading disabled. Launching Uvicorn directly also serves saved data with automatic refresh disabled.

## What is saved for later

| Saved files | Use |
| --- | --- |
| `data/refresh/staging/<run>/` | Downloaded market inputs and provenance for validation and replay. Accepted snapshots retain a copy. |
| `data/refresh/features/<run>/features.parquet` | Dated model inputs used for scoring, dashboard feature values and later replay checks. The annual rollover uses held-out rows from a saved feature file to check repeatability. |
| `results/live_scores/<run>/` | New scores, a combined history and outcomes after 21 sessions. Later publications verify earlier scores against the previous history. The dashboard uses these outputs for rankings and evidence. |
| `data/processed/canonical_panel.parquet` | Frozen historical features and outcomes used for annual training. Refresh features are saved separately, with annual training changes handled by a separate workflow. |

## Manual invocation

From the StockReason root, using the existing environment:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/stockreason-refresh-mpl
.venv/bin/python scripts/refresh/refresh_scores.py --check-upstream
.venv/bin/python scripts/refresh/refresh_scores.py --refresh
```

Use `--check-upstream` to query metadata without downloading snapshots. Use `--download` to stage files without scoring. The full `--refresh` command requests the pinned files only when the remote status is newer than the published date. It validates the overlap, rebuilds point-in-time features, checks cutoffs and weights, scores with the saved fold, and updates the pointer only after the replacement dashboard passes source checks. Failed runs preserve the served version.

For deployments that start Uvicorn directly, a separate optional cron entry for a machine already on Asia/Kolkata time is:

```cron
30 22 * * * cd "/Users/aryan/Documents/AI Projects/StockReason" && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/stockreason-refresh-mpl .venv/bin/python scripts/refresh/refresh_scores.py --refresh
```

On a machine in another timezone, use a scheduler with explicit timezone support or convert the schedule. Keep the job local. The refresh dispatches each session to its matching 2026 or 2027 model pair. Every run rechecks the earlier published scores in the replay window. An unsupported year, missing annual pair or changed model checksum blocks publication. The 2027 fit uses the frozen panel through 23 Nov 2026, with labels realized through 20 Nov. See [readiness and data rights](READINESS.md).

See [the refresh report](../../REFRESH_REPORT.md) for evidence, staging, and serving behavior.
