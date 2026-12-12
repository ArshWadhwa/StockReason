# StockReason after-close refresh

**Published through 11 Dec 2026.** The latest dashboard snapshot contains 1,284 full-universe scores and 400 liquid scores. The refresh added 13 completed sessions after 23 Nov 2026, across 16,725 full-universe stock-dates and 5,200 liquid stock-dates. The original Dashboard v2 bundle remains intact.

## Upstream and staging

- TejHQ reported completed session 2026-12-11 at stage `derived`. Hugging Face returned revision `83542cb1645916952cc371ce3f677394c3f7fcff` and upstream commit time 2026-12-12T08:09:35.000Z UTC, or 13:39:35 IST on 12 Dec. The raw NSE, adjusted NSE and delivery files all contained newer sessions.
- The frozen source was revision `b8e53a9fa047cc28f35af1a789e92525b528f275`, downloaded locally on 24 Nov 2026. The source card describes the data as exchange-public-data. Files remain local and were not committed or pushed.
- The original local download log records the two index endpoints at aswinv90/indian-market-historical-data. Both series retain the saved date index and Open, High, Low, Close, Adj Close and Volume fields. Each extends from 20 Nov to 11 Dec. All cells on their last 60 frozen dates matched exactly. Both indices covered every staged candidate session. No equity or index file recorded a session on 24 Nov.
- Downloaded five revision-pinned Hugging Face files through the authorized dataset and its signed file-delivery redirects. Their bytes and SHA-256 matched the LFS records. The two unauthenticated index downloads were also fingerprinted locally.

[TejHQ status](https://api.tejhq.dev/v1/status) · [Pinned revision](https://huggingface.co/datasets/tejhq/indian-markets/commit/83542cb1645916952cc371ce3f677394c3f7fcff) · [NIFTY 50 source](https://raw.githubusercontent.com/aswinv90/indian-market-historical-data/main/data/INDICES/NIFTY_50.parquet) · [India VIX source](https://raw.githubusercontent.com/aswinv90/indian-market-historical-data/main/data/INDICES/INDIA_VIX.parquet)

| Staged file | Rows | SHA-256 |
| --- | ---: | --- |
| `actions/nse_2026.parquet` | 2,054 | `02e0d4d06049ae586161488c2d4da5d9b8855d194c2dae214636d0e54a969ac7` |
| `delivery/nse/year=2026/nse_2026.parquet` | 589,783 | `ace86b016e70fe6d494ef78c752fe95db608aa9b213e900acc93c3a23059786f` |
| `nse/year=2026/nse_2026.parquet` | 641,804 | `0f55b072c5f73990165eef1da3d2454911cbdd5fc017cea30652cc10c236f72c` |
| `prices_adjusted/nse_2026.parquet` | 641,804 | `44c1d3d8e4fb4434c9dd7382a92b0cb98f5a92a100ab74bfe5fa1b9b11c2cfa6` |
| `symbol_history/nse.parquet` | 4,993 | `b4ad1fe2893a129e99a53b33d3ed782dd9fedf5733079a230db76ed21c095d83` |
| `indices/NIFTY_50.parquet` | 4,720 | `fd99197ff8cc85dd9ea1fc7eb530bf100206ec6c66b224d15b55e60883acab36` |
| `indices/INDIA_VIX.parquet` | 4,601 | `af71e5f9d9d9d7364e7fa7d6c309c8b92b3e842dae800b6df736929f06b5127b` |

[Staging provenance](data/refresh/staging/20261212T134438Z-69a8de54/provenance.json)

## Overlap and date validation

- Raw and adjusted files each shared 602,820 calendar-year keys through the frozen cutoff. Every raw field matched, including OHLC, volume, turnover, previous close and trade count. Delivery matched all 553,511 existing keys. All five equity-file schemas matched.
- All 13 sessions passed checks for duplicate keys, raw price sanity, exact index observations, adjusted price coverage and delivery volumes. EQ counts were within the 2,195–3,292 envelope, defined as 80% to 120% of the median over the preceding 20 frozen sessions.
- Retroactive adjusted prices changed on 975 overlapping stock-dates across six stocks. The largest absolute change was ₹915.50 and the largest relative change was 80%. Two affected stocks belong to the canonical roster. The action feed and staged price ratios independently corroborated the TECHM bonus factor of 0.5 effective 30 Nov and the PATANJALI dividend factor of 0.9968318337 effective 11 Dec.

[Validation log](logs/refresh/20261212T134646Z-57bdd342-validation.json) · [Row-level adjustment changes](data/refresh/staging/20261212T134438Z-69a8de54/audit/20261212T134646Z-57bdd342-adjustment-diff.parquet)

## Historical feature parity and cutoffs

The audit rebuilt 76,173 historical rows over 60 sessions, 27 Aug–23 Nov 2026, using archived inputs on the historical keys. It compared all 58 columns against the original canonical preparation and the 1,287-row saved latest snapshot. Relative tolerance was 1e-6 with absolute floor 1e-10. Divergent availability fails. All supported columns exceeded 99.9%, and historical liquid membership agreed on every row.

The first replay found two differences between the generic feature helper and the frozen model inputs. The stored high-low spread uses the low as denominator. The stored volume ratio divides by trailing 20-observation mean volume plus one. Recovering those formulas resolved both differences. Seven market-linked columns were all null in both checks on the old latest date because the frozen index files ended 20 Nov. They have matching availability, with no numbers to compare on that single date.

The fixed roster includes the 1,840 historical scoring symbols. Staged EQ keys filtered to the roster reproduced the same 76,173 historical observations with zero differences. Ten seed-selected new sessions passed a causal truncation check with later bars, benchmark and filing rows and action steps excluded. Delivery was separately checked with a physically cut-off file on the same ten sessions. Ex-date steps establish a continuous return history, and the MACD value is normalized to the scoring session’s price scale.

| Feature | Prepared agreement | Maximum absolute difference | Maximum relative difference | Latest saved snapshot agreement |
| --- | ---: | ---: | ---: | ---: |
| `ret_1d` | 100.0000% | 5.65e-08 | 5.95e-08 | 100.0000% |
| `ret_5d` | 100.0000% | 5.84e-08 | 5.93e-08 | 100.0000% |
| `ret_10d` | 100.0000% | 5.92e-08 | 5.94e-08 | 100.0000% |
| `ret_21d` | 100.0000% | 1.05e-07 | 5.93e-08 | 100.0000% |
| `ret_63d` | 100.0000% | 1.13e-07 | 5.94e-08 | 100.0000% |
| `ret_126d` | 100.0000% | 1.19e-07 | 5.93e-08 | 100.0000% |
| `vol_20d` | 100.0000% | 2.3e-07 | 5.96e-08 | 100.0000% |
| `vol_60d` | 99.9737% | 1.17e-07 | 5.93e-08 | 100.0000% |
| `dist_ma20` | 99.9947% | 4.22e-08 | 1 | 100.0000% |
| `dist_ma50` | 99.9934% | 5.95e-08 | 1 | 100.0000% |
| `dist_ma200` | 100.0000% | 1.06e-07 | 1e-05 | 100.0000% |
| `rsi_14` | 99.9816% | 7.24e-06 | 1.9e-07 | 100.0000% |
| `hl_spread` | 100.0000% | 1.38e-08 | 5.96e-08 | 100.0000% |
| `vol_ratio_20d` | 100.0000% | 9.53e-07 | 5.95e-08 | 100.0000% |
| `log_turnover` | 100.0000% | 9.54e-07 | 5.94e-08 | 100.0000% |
| `nifty50_ret_1d` | 100.0000% | 9.22e-10 | 5.48e-08 | both all-null |
| `nifty50_ret_5d` | 100.0000% | 2.73e-09 | 5.01e-08 | both all-null |
| `nifty50_ret_21d` | 100.0000% | 6.23e-09 | 4.82e-08 | both all-null |
| `nifty50_vol_20d` | 100.0000% | 6.86e-09 | 4.99e-08 | both all-null |
| `india_vix_level` | 100.0000% | 0 | 0 | 100.0000% |
| `india_vix_change_5d` | 100.0000% | 0 | 0 | both all-null |
| `market_breadth_pct_up` | 100.0000% | 2.93e-08 | 4.92e-08 | 100.0000% |
| `excess_ret_market_1d` | 100.0000% | 3.31e-08 | 5.94e-08 | both all-null |
| `excess_ret_market_21d` | 100.0000% | 1.18e-07 | 5.94e-08 | both all-null |
| `cross_sec_volume_pctile` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `cross_sec_turnover_pctile` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `cross_sec_vol_pctile` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `promoter_pct` | 100.0000% | 3.66e-06 | 5.71e-08 | 100.0000% |
| `promoter_change_qoq` | 100.0000% | 1.68e-06 | 5.4e-08 | 100.0000% |
| `promoter_change_yoy` | 100.0000% | 9.16e-07 | 5.4e-08 | 100.0000% |
| `fii_pct` | 100.0000% | 1.83e-06 | 5.71e-08 | 100.0000% |
| `fii_change_qoq` | 100.0000% | 6.87e-07 | 5.71e-08 | 100.0000% |
| `dii_pct` | 100.0000% | 3.05e-06 | 5.71e-08 | 100.0000% |
| `dii_change_qoq` | 100.0000% | 4.58e-07 | 5.4e-08 | 100.0000% |
| `institutional_pct` | 100.0000% | 3.66e-06 | 5.71e-08 | 100.0000% |
| `institutional_change_qoq` | 100.0000% | 9.16e-07 | 5.4e-08 | 100.0000% |
| `public_pct` | 100.0000% | 3.66e-06 | 5.66e-08 | 100.0000% |
| `public_change_qoq` | 100.0000% | 1.68e-06 | 5.4e-08 | 100.0000% |
| `smart_money_delta` | 100.0000% | 7.63e-07 | 5.4e-08 | 100.0000% |
| `delivery_pct` | 100.0000% | 0 | 0 | 100.0000% |
| `abnormal_delivery_ratio` | 100.0000% | 0 | 0 | 100.0000% |
| `delivery_pct_spread` | 100.0000% | 0 | 0 | 100.0000% |
| `turnover_ratio_20d` | 100.0000% | 9.52e-07 | 5.94e-08 | 100.0000% |
| `amihud_illiquidity` | 100.0000% | 8.6e-05 | 5.94e-08 | 100.0000% |
| `is_trading_resumption` | 100.0000% | 0 | 0 | 100.0000% |
| `is_prolonged_suspension` | 100.0000% | 0 | 0 | 100.0000% |
| `macd_pct` | 99.9567% | 3.31e-08 | 0.00179 | 100.0000% |
| `risk_momentum_21` | 100.0000% | 2.32e-05 | 5.94e-08 | 100.0000% |
| `risk_momentum_63` | 100.0000% | 2.38e-07 | 5.94e-08 | 100.0000% |
| `proximity_high_252` | 99.9579% | 2.98e-08 | 5.92e-08 | 100.0000% |
| `atr_pct` | 100.0000% | 1.55e-08 | 5.96e-08 | 100.0000% |
| `beta_60` | 100.0000% | 1.34e-07 | 5.93e-08 | 100.0000% |
| `rank_ret_21d` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `rank_ret_63d` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `rank_vol_20d` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `rank_macd_pct` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |
| `rank_promoter_pct` | 100.0000% | 2.98e-08 | 5.95e-08 | 100.0000% |
| `rank_delivery_pct` | 100.0000% | 2.98e-08 | 5.91e-08 | 100.0000% |

A blank relative maximum means a zero reference value made relative error undefined. The JSON retains both sets of maximum differences, comparison denominators and null counts.

[Feature parity results](logs/refresh/offline-parity-rechecked.json) · [Ten cutoff proofs](logs/refresh/prospective-verified.json)

## Frozen model fidelity

| Cohort | 2026 scores checked | Rank agreement | Maximum score difference | Daily 2026 Rank IC |
| --- | ---: | ---: | ---: | ---: |
| Full | 280,412 | 100.00% | 0.0 | 0.10908081 |
| Liquid | 88,400 | 100.00% | 0.0 | 0.07865107 |

Both refits reselected 80 trees using the original 24/48/80 grid. The annual fold uses the same target, random seed, embargo, eligibility, and every-tenth-session stride. The calendar training cutoff was 31 Dec 2025 and the last eligible fit-grid observation was 01 Dec 2025. The saved models are reused for the rest of 2026.

[Model manifest](models/experimental/t1_2026fold/manifest.json) · [Fidelity log](logs/refresh/score-fidelity.json)

## Published sessions and outcome policy

| NSE session | Full scores | Liquid scores | Stale or missing ownership |
| --- | ---: | ---: | ---: |
| 2026-11-25 | 1,287 | 400 | 30 |
| 2026-11-26 | 1,287 | 400 | 30 |
| 2026-11-27 | 1,287 | 400 | 30 |
| 2026-11-30 | 1,287 | 400 | 30 |
| 2026-12-01 | 1,287 | 400 | 30 |
| 2026-12-02 | 1,287 | 400 | 30 |
| 2026-12-03 | 1,287 | 400 | 30 |
| 2026-12-04 | 1,287 | 400 | 30 |
| 2026-12-07 | 1,288 | 400 | 30 |
| 2026-12-08 | 1,286 | 400 | 30 |
| 2026-12-09 | 1,286 | 400 | 30 |
| 2026-12-10 | 1,285 | 400 | 30 |
| 2026-12-11 | 1,284 | 400 | 30 |

Of the 390 unavailable ownership rows, 299 lacked a known filing and 91 had a filing older than 120 days. The fit’s missing-value path was reused.

The active Evidence page has 16,497 newly observable nominal outcomes across 13 earlier score dates from 2026-10-26 through 2026-11-11. The latest outcome realization was 11 Dec. The 13 new score dates still have null 21-session outcomes.

The outcome proof checked 74,646 saved valid labels. All dates matched the 21-session calendar and the saved target-price formula reproduced the labels exactly. Of 74,624 records with both raw close endpoints, 74,622 matched exactly. Two INOXGREEN records crossed a demerger and the archive uses a different target price. Another 22 lacked both observed closes. Those archived labels were preserved. The new ledger leaves 49 action-sensitive outcomes unavailable rather than estimating proceeds.

The first version of the evidence aggregation picked up some historical missing labels whose horizons were already complete before the refresh. I corrected the cutoff and rebuilt the ledger, then switched the verified dashboard pointer atomically. The 13 score partitions were reused without modification. The earlier evidence version is retained for audit and is outside the serving pointer.

[Active dashboard manifest](data/refresh/accepted/20261212T141208Z-7c99a61c/dashboard/manifest.json) · [Original 13 date partitions](results/live_scores/20261212T140503Z-858dafbd) · [Corrected outcome ledger](results/live_scores/20261212T141208Z-7c99a61c/outcomes.parquet)

## Run and verify

```sh
.venv/bin/python scripts/refresh/refresh_scores.py --check-upstream
.venv/bin/python scripts/refresh/refresh_scores.py --refresh
.venv/bin/python scripts/refresh/refresh_scores.py --validate-stage 20261212T134438Z-69a8de54
.venv/bin/python scripts/refresh/parity.py --output logs/refresh/another-parity-replay.json
sh scripts/check_offline.sh
node --test tests/dashboard_format.test.mjs
node tests/dashboard_smoke.mjs
.venv/bin/python scripts/dataset_value/checksums.py verify docs/refresh/protected.sha256
```

The first pass used the individual download, validation, parity, fidelity, feature-build and publisher entry points before the full command was tested as an upstream no-op. An offline replay against the final pointer also returned zero additions and an identical SHA-256 pointer. No cron or launchd schedule was installed.

The refreshed API reads the accepted date and shows the ranking as-of, model cutoff, last successful refresh and latest attempt separately. A verified replacement becomes visible through a single pointer swap. The first bad day and all later dates are excluded from scoring. Publication currently requires the validated prefix to reach the exact adjusted-data revision date, to avoid mixing a truncated snapshot with later chart adjustments.

**Verification.** 100 Python tests passed including all original 83. Four frontend unit tests, TypeScript, Oxlint and a six-page Chrome smoke test passed. The local API confirmed 11 Dec, 1,284 full names, 400 liquid names and a fresh trading-session status. All 680 pre-existing protected files matched their SHA-256 seal.

### Remaining risks

1. Upstream delivery can be late. One missing or materially changed equity or index input stops publication and the dashboard retains the verified snapshot.
2. Corporate actions can revise historical adjusted prices. Structural windows without verified endpoint or economic-proceeds definitions stay unavailable.
3. The frozen roster and annual model are deliberate boundaries. New listings outside the 1,840 names need a verified eligibility rule. The 2027 model still needs the next scheduled annual fit and replay check.

[Optional scheduling and manual launch](docs/refresh/SCHEDULING.md) · [Final checksum verification](docs/refresh/protected-verification.txt)
