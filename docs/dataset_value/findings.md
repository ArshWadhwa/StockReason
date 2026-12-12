# Dataset notes

## A. Prices, actions, ticker changes and metrics

The canonical close reconstructs raw-price returns, with 361,039 mismatches to stored `ret_21d` above 0.00001. Vendor adjusted-close ratios exactly reproduce all 4,424,705 comparable same-ISIN 21-observation values. The same comparison produces zero adjusted gaps across 4,333,594 and 4,197,799 comparisons for 63 and 126 observations. The return features already incorporate vendor adjustments.

In a 21-observation lookback containing a matched action, raw returns disagree on 547/547 split windows, 6,671/6,776 bonus windows, 106/1,539 demerger windows and 164/3,594 rights windows. Adjusted-return disagreements are zero in these checked windows. Counts can overlap across action types. The forward-label extreme analysis uses nominal forward labels, which have a different construction and horizon direction.

The extreme-return diagnostic uses same-ISIN ex-dates in the label window, plus exact ticker fallback only for records missing ISIN. A match identifies a candidate explanation. It cannot validate all economic returns or distinguish identifier errors, stale quotes, floors and genuine large moves among unmatched rows. [Adjusted feature checks](../../results/dataset_experiments/diagnostic_price_returns.json) · [By action/window](../../results/dataset_experiments/diagnostic_action_windows.json) · [Forward extremes](../../data/derived/canonical_nominal_extremes.provenance.json)

The 2025 vendor metrics check joined 306,061 date/ticker rows. At relative and absolute tolerance 0.00001, recomputation agreed on 243,617/276,384 for 252-observation returns, 1,436/297,966 for YTD, 268,988/285,432 for 52-week high distance, 266,175/285,432 for low distance, and 300,459/304,507 for 20-day average turnover. The checks use canonical-observation windows, adjusted closing highs and lows, the previous calendar year’s final canonical close for YTD, and current-inclusive turnover for vendor comparison only. Window and anchor definitions can explain gaps and the file does not establish release vintage. Vendor metrics stop at 2026-10-30, compared with the panel’s 2026-11-23. [Vendor metric checks](../../results/dataset_experiments/diagnostic_vendor_metrics.json)

## B. Liquid membership and survivorship

On 1,697 comparable score sessions, both lists have 400 securities and share a mean 364.8, or mean Jaccard 83.9%. The panel uses a daily rolling 60-session median, a minimum close of ₹20 and a prolonged-suspension filter. The vendor uses dated monthly windows and a 63-session average-turnover field. Vendor release timing is unverified. Its agreement supports independent monitoring.

There are 453 ISINs with multiple historical NSE ticker spellings. The report’s inactivity sensitivity retains the original model scores and removes 539 tickers whose final canonical quote fell more than 60 calendar days before panel end. The ex-post group includes possible renames, listing changes, coverage gaps and genuine exits. The last labeled window has mean return 4.34% and median 1.96% across those 539 ticker histories. It can end before the final available quote. [Liquidity and inactivity checks](../../results/dataset_experiments/diagnostic_liquidity_attrition.json)

## C. Quarterly statements

Of 8,039 source rows, 1,906 map to 148 date-valid canonical symbols before availability and deduplication filters. The 3,705 numeric BSE rows span 516 scrips. Zero have a verifiable numeric-scrip-to-ISIN history in the local crosswalk. There are 4,317 missing bases, one invalid quarter/report date pair and 2,366 rows with identical reported and quarter-end dates. That last concentration merits checking against original exchange release records before operational use.

The research rule activates the unambiguous first statement at the first exchange session strictly after `report_date`. It rejects later versions, compares only previously available quarters of the same basis, and expires forward-carried features after 180 days. Of 1,015 eligible first statements across 140 symbols, actual nonnull features cover 132 symbols and 72,870 stock-days from 2019 through 2026. Candidate and permuted values produce identical scores, with zero financial-feature splits in every screened tree. The measured gain comes from the changed model design matrix and supplies no evidence that the statement values improve rankings. Coverage and original receipt dates are prerequisites for a stronger test. [Coverage](../../results/dataset_experiments/candidate_coverage.json) · [Filing diagnostics](../../results/dataset_experiments/diagnostic_quarterly_brsr.json)

## D. Annual and BRSR

Annual core data has 457 calendar-year and 19 irregular-period rows. NBFC has one calendar-year row. The remaining fiscal labels do not establish the exact period end or original public timestamp. The `xyear_notes` proxy search marks 18,207 core, 349 bank, 372 NBFC and 70 insurer rows for restatement or later-fill language. Counts are regex flags for review. Per-year raw coverage is in the diagnostics. A fiscal-end-plus-270-day lag cannot bound revisions or later-report fills and cannot qualify as `proxy_vintage` under the hard rule.

BRSR tables have repeated ticker-period keys because each report contributes many lines and metrics. The sampled records and sparse schema support availability research conditional on original filing timestamps and consistent line-item definitions. BRSR modeling was skipped. [Annual period and notes checks](../../results/dataset_experiments/diagnostic_ownership_annual.json) · [BRSR sample](../../results/dataset_experiments/diagnostic_quarterly_brsr.json)

## E. Announcements

The 517,737 dissemination timestamps are naive. A fixed comparison of UTC and India-local interpretations gives different next opens for 3,608 rows. The release table has 9,067 flag-check timestamps after dissemination, and 8,670 nonnull entries each for `ai_summary` and `ai_reader`. The event and model studies exclude AI, grades, flags, and all flag-review fields. They use reproducible categories and counts only. The eligible next-open calculation explicitly assumes 09:15 local. In the separate event study, 241,792 announcements have both same-ISIN equity opens and NIFTY 50 open observations. Results overlap and are descriptive.

| Category | Distinct ISIN/entry windows | Mean 21-session excess return | Median |
| --- | ---: | ---: | ---: |
| Results | 5,078 | −0.89% | −2.08% |
| Dividend | 2,239 | +1.07% | −0.52% |
| Buyback | 140 | −2.25% | −2.31% |
| Order awards | 1,319 | −0.91% | −2.81% |
| Board meetings | 10,800 | −0.36% | −1.81% |
| Pledge/insider category matches | 0 | — | — |

The pledge/insider count describes the exact category regex within the verified sample. It does not measure events buried in attachment text. Keep event timing and coverage visible on any monitoring display. [Event quality and return results](../../results/dataset_experiments/diagnostic_events.json) · [Forward-only protocol](announcements_protocol.md) · [Matched model results](../../results/dataset_experiments/announcements_forward.json)

## F. Index histories

The trial uses point-in-time lagged stock-specific NIFTY 500 and Midcap 50 beta, a two-factor residual return and idiosyncratic volatility. Same-factor adjusted-close ratios cancel a constant retrospective adjustment. Cross-factor ratios and gaps in the immediate preceding session are excluded. The separate `NIFTY.csv` contains `index_name`, `shares_traded` and `turnover_cr`, and six series of 2,843 rows each. Those series are NIFTY 50, Auto, Bank, FMCG, IT and Pharma. No broad, date-valid security-to-sector map was established. The quarterly sector labels cover just the sample. [Index CSV checks](../../results/dataset_experiments/diagnostic_exchange_checks.json)

## G. Raw delivery, NSE and BSE

At the last canonical session of each test year, all 8,204 sampled stock-dates match raw NSE delivery on ticker, date, series, delivery percentage and volume. The canonical panel lacks a delivery-quantity field at this join. In the overlapping NSE/BSE sample, 6,832 unambiguous same-day and same-ISIN closes had median absolute relative difference 0.118%. There were 593 pairs with a gap exceeding 1%. BSE includes 232 observed ISINs absent from NSE symbol history. These are cross-exchange coverage and price-surveillance findings. The rank trial used only previous-session NSE opening gap and intraday range divided by price and turnover. [Raw exchange checks](../../results/dataset_experiments/diagnostic_exchange_checks.json)

## H. Ownership alternatives and pilots

All 64,187 wide ownership rows match an existing flat row on the common numeric levels. The delta view carries the same levels and exactly reproduces the tested promoter, FII and DII one- and four-observation differences. The alternate views omit the original filing timestamps used for timing, and the latest-per-ticker signals are unsuitable for historical replay. The pilot news and sentiment cover 16 ticker strings each in 2026, with 319 headline rows and 230 feature rows. Exact canonical ticker overlap is zero before normalization. [Ownership field checks](../../results/dataset_experiments/diagnostic_ownership_annual.json) · [Full inventory](inventory.md)

## I. Absent source families

The filename, parquet schema and CSV-header scan found no daily FII/DII flow, F&O open interest or put-call ratio dataset in the checked data tree. This is a finding about the local files. Ownership percentages are holdings snapshots, with a different meaning from flows. [Schema scan](../../results/dataset_experiments/inventory.json)
