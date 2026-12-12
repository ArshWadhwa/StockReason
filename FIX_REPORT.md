# StockReason repair report

## Scope and verification

Work is on local branch `fix/audit-2026-12`. The existing dirty ranking upgrade was recorded in baseline commit `09c4768` on the repair branch, before any repair changes. Main and remote refs were left alone.
Existing data, native weights, legacy models, archived prediction tapes, saved ranking JSON and the audit were outside the edit set. The only new path in data is its requested Markdown contract. The corrected outputs are under a new subdirectory. No forecasting artifacts were retrained and no data or packages were downloaded.

Baseline suite: **28 passed in 22.33s**. Final suite in the installed checkout: **54 passed in 51.95s**. The local npm-installed TypeScript checker and Oxlint exited zero.

## Finding status

| Finding | Status | Commit | Files changed |
| --- | --- | --- | --- |
| F-001 | FIXED | `61db1ff` | `api/data_hub.py`, `frontend/src/components/BacktestView.tsx`, `frontend/src/types.ts`, `tests/test_api_v014.py`, `tests/test_repair_001.py` |
| F-002 | FIXED | `24fbab0` | `frontend/src/components/LandingHome.tsx`, `tests/test_repair_002.py` |
| F-003 | FIXED | `3e6dad8` | `.venv`, `api/data_hub.py`, `frontend/src/App.tsx`, `frontend/src/components/LandingHome.tsx`, `frontend/src/components/PriceChartView.tsx`, `frontend/src/components/SignalsView.tsx`, `frontend/src/types.ts`, `tests/test_api_v014.py`, `tests/test_repair_003.py` |
| F-004 | FIXED | `cb40cf1` | `api/data_hub.py`, `api/main.py`, `api/service.py`, `tests/test_repair_004.py` |
| F-005 | FIXED | `4830f13` | `api/data_hub.py`, `api/main.py`, `frontend/src/components/SignalsView.tsx`, `tests/test_api_v014.py`, `tests/test_repair_005.py` |
| F-006 | PARTIAL | `bedc5b6` | `README.md`, `pipeline/01_ingestion.py`, `pipeline/02_cleaning.py`, `pipeline/03_preprocessing.py`, `pipeline/04_feature_engineering.py`, `pipeline/05_data_splitting.py`, `pipeline/06_training.py`, `pipeline/07_evaluation.py`, `pipeline/08_prediction.py`, `tests/test_repair_006.py` |
| F-007 | FIXED | `9a5c1ab` | `frontend/src/types.ts`, `src/inference/forecast.py`, `src/inference/predictor.py`, `src/utils/calendar.py`, `tests/test_repair_007.py` |
| F-008 | PARTIAL | `5854144` | `api/data_hub.py`, `tests/test_repair_008.py` |
| F-009 | FIXED | `a0358f7` | `api/data_hub.py`, `api/main.py`, `api/service.py`, `src/evaluation/ranking_experiment.py`, `src/inference/predictor.py`, `src/inference/releases.py`, `tests/test_ranking_upgrade.py`, `tests/test_repair_009.py` |
| F-010 | PARTIAL | `d6de04b` | `data/DATA_CONTRACTS.md`, `scripts/feature_coverage.py`, `tests/test_repair_010.py` |
| F-011 | PARTIAL | `8005d94` | `src/evaluation/exit_provenance.py`, `src/evaluation/legacy_replay.py`, `tests/test_repair_011.py` |
| F-012 | FIXED | `5fab390` | `src/risk/intervals.py`, `src/risk/volatility.py`, `tests/test_repair_012.py` |
| F-013 | FIXED | `dfaa5a1` | `src/evaluation/legacy_replay.py`, `src/evaluation/ranking_experiment.py`, `src/evaluation/walk_forward.py`, `tests/test_ranking_upgrade.py`, `tests/test_repair_013.py` |
| F-014 | FIXED | `649c4f5` | `README.md`, `docs/archive/results-before-audit.md`, `docs/results.md`, `scripts/archive_benchmark_report.py`, `tests/test_repair_014.py` |
| F-015 | FIXED | `d7314f2` | `api/main.py`, `api/service.py`, `tests/test_repair_015.py` |
| F-016 | FIXED | `37bd741` | `results/ranking_upgrade/corrected/basket_win_rate.json`, `results/ranking_upgrade/corrected/legacy_execution.json`, `scripts/win_rate_report.py`, `tests/test_repair_016.py` |
| F-017 | FIXED | `592607b` | `scripts/archive_benchmark_report.py`, `src/evaluation/metric_definitions.py`, `src/evaluation/walk_forward.py`, `tests/test_repair_017.py` |
| F-018 | PARTIAL | `96b3d9d` | `.github/workflows/offline-checks.yml`, `README.md`, `pyproject.toml`, `requirements.lock`, `scripts/check_offline.sh`, `tests/test_repair_018.py` |
| F-019 | PARTIAL | `3ea8ef9` | `api/data_hub.py`, `api/main.py`, `api/service.py`, `frontend/src/components/SignalsView.tsx`, `tests/test_repair_019.py` |
| F-020 | FIXED | `cdcbc4a` | `docs/ACTIVE_CODE_MAP.md`, `tests/test_repair_020.py` |

**14 fixed, 6 partial, 0 entirely blocked.** A final cross-route verification commit carries integration regressions and the report, separate from the 20 finding commits.

## Test-first results and decisions

### F-003

- Before: `tests/test_repair_003.py` → 1 failed in 1.43s.
- After: full suite → 29 passed in 10.02s.
- Decision: One public research-only policy. Archived nominal requests retain an explicitly separate baseline path. A calibration Boolean alone never activates recommendations.

### F-002

- Before: `tests/test_repair_002.py` → 1 failed in 0.02s.
- After: full suite → 30 passed in 9.26s.
- Decision: Removed demo ticks and stock calls from production states and removed the default ticker. The first returned stock is selected only after a real universe loads.

### F-001

- Before: `tests/test_repair_001.py` → 1 failed in 1.32s.
- After: full suite → 31 passed in 8.62s.
- Decision: Returned unavailable rather than treating archived summary aggregates as a verified serving execution ledger.

### F-019

- Before: `tests/test_repair_019.py` → 1 failed in 1.21s.
- After: full suite → 32 passed in 8.86s.
- Decision: Exposed explicit missing values on watchlist, sentiment, OHLC chart and selected risk/report surfaces. Kept cached text as archived context. Some legacy diagnostic fields still expose fallback-derived values and are not release-quality.

### F-007

- Before: `tests/test_repair_007.py` → 1 failed in 0.24s.
- After: full suite → 33 passed in 9.22s.
- Decision: Where index observations exist, used observed NIFTY tapes. Used canonical sessions outside the index span. Dates beyond evidence return null with a warning. The canonical-only count differs for January 2024, so the serving calendar prefers the NIFTY tapes.

### F-005

- Before: `tests/test_repair_005.py` → 1 failed in 1.49s.
- After: full suite → 34 passed in 9.40s.
- Decision: Refresh time is the loaded file modification time. Source observation date, archived forecast origin and quoted price origin are separate. File fingerprint changes trigger revalidation and refresh.

### F-004

- Before: `tests/test_repair_004.py` → 2 failed in 1.50s.
- After: full suite → 36 passed in 9.80s.
- Decision: Calibrate and evaluate only 21-session No-Change intervals and suppress other bands. A request date limits input, realization dates bound the calibration split, and insufficient history returns unavailable.

### F-012

- Before: `tests/test_repair_012.py` → 2 failed in 0.91s.
- After: full suite → 38 passed in 9.07s.
- Decision: Used all required observations, squared-return HAR inputs, and a one-based conformal order statistic. Residuals 1 through 60 at 80% select 49.

### F-008

- Before: `tests/test_repair_008.py` → 1 failed in 1.29s.
- After: full suite → 39 passed in 8.99s.
- Decision: Exposed deterministic content identities and archival result labels. Exact originating experiment IDs for original native artifacts were never persisted and were not invented.

### F-009

- Before: `tests/test_repair_009.py` → 1 failed in 1.37s.
- After: full suite → 40 passed in 10.09s.
- Decision: Verified all declared native artifact hashes before use. Current disk layout remains v1. Future releases install into immutable version directories and one active pointer is replaced after verification. New experiments default to a new output path.

### F-014

- Before: `tests/test_repair_014.py` → 1 failed in 0.02s.
- After: full suite → 41 passed in 9.03s.
- Decision: Generated matched price and signed accuracy tables from saved predictions. The old results document is archived, the old README remains in Git history, and misattributed regime rows are no longer served under an active model.

### F-017

- Before: `tests/test_repair_017.py` → 1 failed in 0.82s.
- After: full suite → 42 passed in 8.97s.
- Decision: Shared signed close return accuracy, strictly positive excess accuracy and nullable daily rank association. Portfolio annualization uses the full scheduled period count. The dormant legacy conventions are different from active metrics.

### F-013

- Before: `tests/test_repair_013.py` → 1 failed in 0.80s.
- After: full suite → 43 passed in 9.06s.
- Decision: Tracked signed notionals and charged turnover on observed exposure. Unknown quotes reserve cash, and missing counts are actual slot counts. The corrected archived replay is separate from old results.

### F-011

- Before: `tests/test_repair_011.py` → 1 failed in 0.85s.
- After: full suite → 44 passed in 10.89s.
- Decision: Counted unknown adjusted-open exit proceeds and retained explicit nominal versus adjusted-open return types. Extreme exclusion is an ex-post cash sensitivity, not an executable trading rule. Full corporate-action and delisting reconciliation remains unavailable.

### F-015

- Before: `tests/test_repair_015.py` → 1 failed in 1.89s.
- After: full suite → 45 passed in 10.66s.
- Decision: Used configurable local-only default origins, input validation, safe HTTP errors, and a generous process-local rate limit. Shared rate limits across workers would require deployment infrastructure.

### F-006

- Before: `tests/test_repair_006.py` → 1 failed in 0.81s.
- After: full suite → 46 passed in 8.85s.
- Decision: Kept the original numbered entry points as clearly labeled read-only diagnostics. Required missing artifacts cause failure. The upstream canonical builder and sources are not available.

### F-010

- Before: `tests/test_repair_010.py` → 1 failed in 0.04s.
- After: full suite → 47 passed in 8.87s.
- Decision: Added the explicitly requested new documentation file under data, without modifying any existing data. Reported physical coverage separately from provenance and did not enable unwired datasets.

### F-018

- Before: `tests/test_repair_018.py` → 1 failed in 0.02s.
- After: full suite → 48 passed in 8.76s.
- Decision: Pinned the installed Mac Python environment through importlib.metadata. The self-hosted workflow requires a pre-provisioned checkout and assets. Runner and wheel availability elsewhere were not tested.

### F-020

- Before: `tests/test_repair_020.py` → 1 failed in 0.02s.
- After: full suite → 49 passed in 9.17s.
- Decision: Added an active path map and a header identifying archived code excerpts. Kept the original contents beneath the headers.

### F-016

- Before: `tests/test_repair_016.py` → 1 failed in 0.23s.
- After: full suite → 50 passed in 9.22s.
- Decision: Added a seeded archive-only basket replay and regression coverage. Fixture cases include synthetic incomplete releases, future-price shocks, short-notional drift, incomplete forward windows, and tape-relative basket comparisons.

## Blocked follow-up work

- **Original data/model reproducibility (F-006, F-008, F-010):** requires the original panel builder, frozen sources and dated publication vintages, original run IDs and row-level out-of-sample scores. Current model IDs are content fingerprints rather than reconstructed lineage.
- **Executable portfolio and liquid basket comparison (F-011):** requires verified corporate-action cash flows, delisting proceeds, actual execution prices and point-in-time liquidity membership aligned with saved predictions. The archived tape has enough labels for the full nominal comparison, but no 60-session INR turnover series or membership field. The winning newer ranker’s per-stock scores were not saved.
- **Deployment reproducibility (F-018):** requires a provisioned offline CI runner with the locked wheel/environment and immutable local evidence. The workflow was written and local checks passed. No remote runner or clean-machine recreation was exercised.
- **Remaining legacy presentation scope (F-019):** the full risk view has some labeled volatility-model fallback outputs, and the remaining news/price diagnostic endpoints do not have provenance on every field. No approval or calibrated up probability is attached to these values. Complete provenance requires the original ingestion and estimator metadata.

## Changed numbers and semantics

| Measurement | Previous | Corrected | Why |
| --- | --- | --- | --- |
| Public BUY/HOLD/AVOID | 6 / 8 / 2 on the audit snapshot | No calls | The legacy dashboard score does not bypass research abstention. |
| Dashboard calibration samples / trades | 312, 284, 195, 88 / 384 | Unavailable | Those counts had no measured serving ledger. |
| Jan 1, 2024 + 21 serving sessions | Jan 31, 2024 | Feb 1, 2024 | Observed index sessions replace the weekday approximation. |
| Historical Mean archived direction / INR MAE | 51.52% / ₹110.82 | 46.75% / ₹105.43 | Replayed the stored prediction column. |
| High-VIX direction claim | 62.12% presented as ML | 62.12% shrinkage, 52.66% F8, 84.33% observed positive | Matched each archived model and cohort. |
| Archived prediction columns | 25 claimed | 104 measured | Read the Parquet schema. |
| Conformal fixture order statistic | 50th | 49th | Explicit one-based finite-sample order. |
| F8 archived next-open long–short net annualized | 14.9525% | 14.9840% | Same 33 archived periods with corrected short marks, turnover and cash treatment. |
| F8 archived next-open long–short turnover | 66.3164% | 65.3948% | Short liabilities now grow when prices rise. |
| F8 archived next-open long–short missing slots | 63 sleeve-average | 126 summed across both legs | Count convention changed. |
| F8 extreme-cash sensitivity | Not reported | 15.2370% net annualized | Ex-post stress, not a trading rule. |

### Archive-only basket win rates

On the full archived F8 tape and the first-tape-session 21-session schedule, the top decile beat the universe median in **32/34** periods, beat NIFTY 50 in **19/29** verifiable periods, and the long–short spread was positive in **27/34**. The fixed-seed random equal-weight 10% baseline was **30/34**, **17/29**, and **14/34**, respectively. These are close-to-close archived nominal labels on recorded rows, with no fills or costs inferred. Five NIFTY windows lacked a complete matching set of saved sessions/returns. The liquid breakdown is unavailable.

## Findings discovered during integration

- The API model report also contained literal Brier/ECE, a constructed confidence interval and portfolio performance values. Removed the unsupported quantities and returned explicit nulls.
- Watchlist charts drew a decorative price-like sparkline from deterministic noise. Removed it and switched the list and digest labels to research context.
- Release, data-origin and calibration tests exercise both the served route and the underlying function. An incomplete-checkpoint fixture failed before the completed-result reader was added. Nullable chart and sentiment fields are rendered as unavailable.

## Commands and audit trail

- Ran `sh /tmp/stockreason-repair/test.sh tests/test_repair_<ID>.py` before each finding and the same runner without a path after each, with bytecode, pytest cache writes and network downloads disabled. The numbered fixture files distinguish synthetic records from local artifact tests.
- Ran `python scripts/archive_benchmark_report.py` against the preserved archive. Ran `python -m src.evaluation.legacy_replay --model F8_direct_log --output <new-path>` and `python scripts/win_rate_report.py --output results/ranking_upgrade/corrected/basket_win_rate.json`.
- Ran `sh scripts/check_offline.sh`, `git diff 09c4768 --check`, and a source-only search for the removed calibration counts, fallback Sharpe, demo prices, estimated trades and Monte Carlo Dropout label. The application source search returned no matches.
- The prior API tests were kept. Assertions were corrected where they required the unsafe behavior: pre-approval BUY/HOLD/AVOID, a nonempty unverified backtest, always-healthy/active flags, and transaction costs for an unavailable, unfilled leg. The same-date fixture now supplies a synthetic hash-verified manifest.

## Final checkout and environment verification

A staging symlink to the local virtual environment was accidentally included in the first repair commit. The local fast-forward replaced the ignored environment directory with a self-referencing link. Commit `ac78d29` removed the link from Git and added a rule to ignore both directory and symlink layouts. The checkout environment was then rebuilt from the pinned lock with the existing local uv cache. Offline sync resolved and installed all 98 locked packages. No packages were downloaded.

Reran `sh scripts/check_offline.sh` in the restored checkout. It returned 54 passing tests, successful TypeScript compilation and successful Oxlint. Ran `shasum -a 256 -c` against before/after digests for the audit, canonical panel, serving native weights and calibration, original benchmark JSON, saved ranking and replay JSON, and archived predictions. All ten checks matched. The repair diff adds the data contract and new corrected outputs while preserving existing research evidence.

## Priority risks still open

1. The ranking model still lacks approval. Historical dashboard context and archived performance do not establish live trading efficacy.
2. Adjusted-open returns do not prove executable fills or economic exit proceeds, particularly around delistings and actions.
3. The full rebuild, liquid historical score tape and clean-machine CI reproduction require evidence or infrastructure absent from this checkout.
