# StockReason dashboard v2

The dashboard ranks the locally saved stock universe by relative position for a 21-session horizon. Select a cohort before comparing ranks. A stock can have distinct scores in the full and liquid models. The dated research interface is exposed at `/`; the earlier interface is retained under the unlinked `/archive` route.

## Build and run

Use the existing Python environment and frontend dependencies. From the repository root, rebuild the compact data bundle:

```sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/stockreason-dashboard-mpl
.venv/bin/python scripts/dashboard/build_dashboard_data.py
```

Launch the existing FastAPI app and Vite in separate terminals:

```sh
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```sh
cd frontend
npm run dev
```

Open [StockReason locally](http://localhost:5173/). Vite proxies `/api` to the backend. The repository’s documented `.venv/bin/python main.py` runs the same FastAPI app. The explicit loopback listener keeps the demo on this machine.

The builder writes five derived files and the manifest under `data/derived/dashboard/`. `stock_history.sqlite` has read-only indexed `price_history` and `rank_history` tables. SQLite supplies one symbol’s rows per detail request. There is no canonical panel or score-tape deserialization in the HTTP router. Startup streams SHA-256 checks for the manifest’s upstream source and derived file records. On local file-version changes, the router re-verifies and keys parsed JSON and symbol-series caches by artifact hash. Invalid or missing data fail closed with an explicit 503. This also applies during an interrupted build. The manifest is written last on a successful rebuild.

## Source and definition map

Paths beginning `experiment/` below refer to `results/dataset_experiments/`. The Source inspector inside each metric popover shows a dated path and links to its hash and row-count record when registered. Source-specific dates take precedence for price, pilot and realized-return windows.

| Page | Element | Value source | Field or records | Definition |
| --- | --- | --- | --- | --- |
| Global | Snapshot, freshness, counts, footer | Derived `manifest.json` | `as_of`, `freshness_sources`, `counts`, `build_commit`, SHA-256 | Age is calendar days in Asia/Kolkata. Fresh through 3 days, aging through 10, stale thereafter. Future or missing source dates are unavailable. |
| Overview and Evidence | Rank IC | `experiment/baseline.json` | `full/liquid.2020–2026/overall.ic` and `nonoverlap` | Mean daily Spearman correlation of saved score and realized nominal return. The second measure uses the fixed non-overlapping 21-session grid. |
| Overview and Evidence | Decile spread | `experiment/baseline.json` | `spread` | Mean daily top-minus-bottom nominal return from the ranking replay. |
| Overview and Evidence | Strategy and random win counts | `experiment/basket_win_rate_observed.json`, `experiment/basket_win_rate.json` | `strategy`, `random_equal_weight`, `long_short_positive`, `beat_nifty_50`, `beat_universe_median` | Original non-overlap comparisons. Random uses stable ticker ordering, a disjoint equal-weight 10% draw and seed 42 plus date ordinal. Each method keeps its own valid-period denominator. |
| Overview and Rankings | Rank, percentile, quintile, distribution | `experiment/baseline_scores.parquet` | `score_full`, `score_liquid`, `symbol`, `liquid` | Rank is descending score with ticker as the tie-breaker. Percentile is 100 × (size − rank + 1) ÷ size. Quintile is 5 − floor(5 × (rank − 1) ÷ size). Q5 is highest. Distributions count the resulting rows. |
| Rankings and Stock | Rank change and rank history | `experiment/baseline_scores.parquet` | `date`, `symbol`, cohort score | Rank change is earlier rank minus current rank exactly 21 tape sessions apart in the same cohort. Series uses the research rebalance grid plus that comparison and the latest date. A missing prior rank stays null. |
| Rankings and Stock | Name, nominal close and turnover | `data/indian-markets/prices_adjusted/nse_*.parquet`, canonical panel | `name`, `close`, `turnover`, `series` | Use one exact date, ticker and canonical series match. Daily traded value and close are in INR. |
| Stock | Adjusted price | Same vendor partitions | `adj_close`, `symbol`, `series`, `isin` | Daily adjusted close over roughly three years. Keep the unambiguous series for the current ticker and ISIN. |
| Rankings, Stock and Risk | Descriptive numeric profile | `models/features_latest.parquet` | `ret_21d`, `ret_63d`, `vol_20d`, `vol_60d`, `delivery_pct`, `promoter_pct`, `fii_pct`, `cross_sec_turnover_pctile` | Snapshot values. Returns are adjusted trailing returns. Realized volatility is saved trailing sample standard deviation × √252. Delivery and ownership are already percentage points. Profile percentiles use average ascending rank among non-null peers within the selected cohort. Turnover uses the original panel percentile. |
| Evidence | Average nominal returns by quintile and decile | `experiment/baseline_scores.parquet` | Cohort score and `target_return_nominal_21d` | On each date form 5 or 10 rank buckets from the entire scored cross-section. Within each bucket average known nominal outcomes. For each bucket average its date means equally, skipping empty date-bucket outcomes. Top minus bottom uses the two resulting bucket means. Counts expose the dates that contributed to each bar. |
| Evidence | Model comparison | `results/ranking_upgrade/ranking_walk_forward.json`, `legacy_replay.json` | `overall` and archived `F8_direct_log` summary | Pooled saved daily Rank IC, 21-session Rank IC and mean decile spread. The legacy replay uses its own 2024–2026 window. |
| Stock and Risk | Pilot interval | Existing `StockReasonDataHub.get_stock_risk_profile`, `data/processed/price_features.parquet` and its local calendar | Nominal coverage, empirical coverage, bounds, real reference date, horizon | Save the module’s eligible 80% 21-session conformal interval and observed coverage offline. Other module outputs and fallback coefficients are outside this display. |
| Stock | Pilot headline and sentiment | `data/raw/news/headlines.parquet`, `data/processed/sentiment_features.parquet` | Exact source ticker after stripping `.NS`, archive title, publisher, news count and saved sentiment mean | Show the pilot’s true per-symbol end date. A headline display policy filters source text containing terms excluded by the product brief. Coverage dates use the entire archive. |
| Risk | Volatility bands, histogram and name extremes | `models/features_latest.parquet`, derived rankings | `vol_20d` and its current cohort percentile | Calm ≤25th percentile, normal >25th and ≤75th, high >75th. Histogram uses equal-width volatility bins through the 95th-percentile boundary and an overflow bucket. Extremes sort by current volatility and ticker. |
| Methodology | Registered, physical and populated features | `feature_registry.json`, `data/processed/canonical_panel.parquet`, `ranking_walk_forward.json` | Families, schema fields, non-null counts, base/extra feature lists | Physical means the column exists. Populated means at least one non-null row. Per-field percentage is non-null rows ÷ all canonical rows. Selected model inputs are distinct from registry and schema counts. |
| Methodology | Dataset verdicts and audit | `DATASET_VALUE_REPORT.md`, `FIX_REPORT.md`, `STOCKREASON_SYSTEM_AUDIT.md`, experiment diagnostics | Verdict rows, unique finding IDs, repair totals, actions and liquidity counts | Literal source extraction and saved diagnostic summaries. |
| Methodology | Findings that did not meet the bar | Saved legacy replay, walk-forward and early selection | `mae`, `accuracy`, `base`, `bss`, early candidates and late gate | Archived INR mean absolute error, pooled direction versus base, calibration skill versus constant, and the absence of an eligible data winner. |

## Verification

```sh
sh scripts/check_offline.sh
node --test tests/dashboard_format.test.mjs
node tests/dashboard_smoke.mjs
```

Run the browser test while both local services are up. It uses the installed Chrome executable through DevTools, blocks nonlocal page requests and accepts `STOCKREASON_CHROME` for an alternate installed executable. Set `STOCKREASON_SCREENSHOTS="$PWD/docs/dashboard/screenshots"` to capture the views. The Vite bundle can be built with `(cd frontend && node_modules/.bin/vite build --manifest --outDir /tmp/stockreason-dashboard-v2-bundle)`.

The full parity suite requires the real local source data and a built bundle. The missing and corrupt artifact cases use temporary fixtures. The protected source verification procedure and final results are in [the build report](DASHBOARD_BUILD_REPORT.md).
