# Optional after-close schedule

Schedule the refresh after 22:30 Asia/Kolkata. The free source status identifies the latest completed published session. Weekends, holidays, a late upstream release, and an already published date all take the ordinary no-new-session path. No scheduler was installed.

## Manual invocation

From the StockReason root, using the existing environment:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/stockreason-refresh-mpl
.venv/bin/python scripts/refresh/refresh_scores.py --check-upstream
.venv/bin/python scripts/refresh/refresh_scores.py --refresh
```

Use `--check-upstream` to query metadata without downloading snapshots. Use `--download` to stage files without scoring. The full `--refresh` command requests the pinned files only when the remote status is newer than the published date. It validates the overlap, rebuilds point-in-time features, checks cutoffs and weights, scores with the saved fold, and updates the pointer only after the replacement dashboard passes source checks. Failed runs preserve the served version.

A simple optional cron entry for a machine whose scheduling timezone is already Asia/Kolkata is:

```cron
30 22 * * * cd "/Users/aryan/Documents/AI Projects/StockReason" && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/stockreason-refresh-mpl .venv/bin/python scripts/refresh/refresh_scores.py --refresh
```

On a machine in another timezone, use a scheduler with explicit timezone support or convert the schedule. Keep the job local. The refresh dispatches each session to its matching 2026 or 2027 model pair. Every run rechecks the earlier published scores in the replay window. An unsupported year, missing annual pair or changed model checksum blocks publication. The 2027 fit uses the frozen panel through 23 Nov 2026, with labels realized through 20 Nov. See [readiness and data rights](READINESS.md).

See [the refresh report](../../REFRESH_REPORT.md) for evidence, staging, and serving behavior.
