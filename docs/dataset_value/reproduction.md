# Reproduction and artifact index

Run locally from the StockReason repository root with its existing Python environment and the checked-in source files. No software installation or network input was used. Start with empty experiment output paths for intentional reruns. The JSON writer refuses to overwrite previous results. The Parquet score writers expect the same precaution. The working cache is `/tmp/stockreason-dataset-value`. Retain it between dependent commands or use an empty cache for a new reproduction. All training commands below use the same four LightGBM threads and limiting environment used in this study.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/stockreason-dataset-value-mpl
.venv/bin/python scripts/dataset_value/checksums.py seal results/dataset_experiments/protected.sha256
.venv/bin/python scripts/dataset_value/inventory.py
.venv/bin/python -m scripts.dataset_value.experiment baseline
.venv/bin/python -m scripts.dataset_value.features
.venv/bin/python -m scripts.dataset_value.screen early
.venv/bin/python -m scripts.dataset_value.screen late
.venv/bin/python -m scripts.dataset_value.diagnostics
.venv/bin/python -m scripts.dataset_value.join_checks
.venv/bin/python -m scripts.dataset_value.announcement_screen
.venv/bin/python -m scripts.dataset_value.baseline_tables
.venv/bin/python scripts/feature_coverage.py --include-research
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python scripts/dataset_value/checksums.py verify results/dataset_experiments/protected.sha256
```

The baseline and announcement commands write baskets themselves. Before the final format-compatible basket export in a rerun, move the individual baseline and announcement basket JSON files aside so the exclusive writer can recreate them. The allocator checks enforce a 9 GB process limit for the largest ranking fits. Peak process RSS in the recorded baseline and final early screen was 6.14 GB and 4.70 GB. Data inventory and exchange checks use bounded DuckDB scans. The local feature cache is scratch, not a production data dependency.

| Output | Evidence |
| --- | --- |
| [Baseline score tape](../../results/dataset_experiments/baseline_scores.parquet) | One out-of-sample row per observed scored stock-date, separately fit pooled and liquid scores, the date-specific liquid flag, nominal outcome, realization date and existing execution return |
| [Baseline metrics](../../results/dataset_experiments/baseline.json) | Daily and non-overlap IC, decile spread and tree counts for each year |
| [Complete-leg baskets](../../results/dataset_experiments/basket_win_rate.json) and [observed-member sensitivity](../../results/dataset_experiments/basket_win_rate_observed.json) | Uses the corrected report’s top-level layout, plus observed counts and explicit null-outcome policies |
| [Early screen](../../results/dataset_experiments/early_selection.json) and [late gate](../../results/dataset_experiments/late_selection.json) | Per-year candidate and control metrics, paired confidence intervals and matches. Per-candidate daily Parquets and basket JSON use the same tag. |
| [Announcement forward study](../../results/dataset_experiments/announcements_forward.json) | Same-window short-history baseline, announcement and control metrics. The two cohort score tapes contain all three scores. |
| [Action provenance](../../data/derived/canonical_nominal_extremes.provenance.json) | Named canonical, adjusted and action inputs and classification rule |
| [Repeatability](../../results/dataset_experiments/repeatability.json) | Identical IC and spread results after re-running the same eight early configurations to log splits and correct random-basket pairing |
| [Integrity seal](../../results/dataset_experiments/protected.sha256) and [final verification](../../results/dataset_experiments/protected-verification.log) | SHA-256 of protected pre-existing artifacts |

Record of execution failures before the screen produced usable results. The baseline first attempt collided with the liquid flag name. The inventory first attempt hit the 900 MB DuckDB limit and was retried with 2,200 MB. Feature construction raised on the pandas `isin` accessor name, then on incompatible mapped ticker dtype, then on a nullable financial value. These were implementation retries. Their logs are included and they generated no candidate-selection result.

The outputs report outcomes by year and pooled across sessions. The formal early choice uses 2020–2023 evaluation folds with training histories ending before each evaluation year. For any hypothetical late comparison, the same embargo and realization purge apply. The separate announcements study restricts its training examples to history beginning in February 2024. No cross-study ranking was used to reopen the holdout for the four candidates.
