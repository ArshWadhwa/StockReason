# StockReason unused-data value investigation

## Decision

**No new ranking feature earned adoption.** T1 reproduced at **0.08824 daily Rank IC** across the full universe and **0.06587** on the liquid-400. The four preregistered groups either reduced liquid-universe IC or failed a shuffled control. No group entered the frozen 2024–2026 ranking comparison. The separately fitted 2025–2026 announcement study showed no reliable full-universe gain.

The clearest improvement is in data quality. Vendor adjusted closes exactly reproduce the canonical 21-, 63- and 126-observation feature returns across the checked same-ISIN rows. Corporate-action matches help audit nominal label outliers, and the monthly vendor liquid list provides an independent check on daily eligibility. The new score tape makes the liquid basket comparison reproducible and shows how much missing exits change the results.

**Single best next investment** is original, timestamped exchange filings with a dated BSE scrip–ISIN–NSE crosswalk. It would resolve the quarterly sample’s key identity and availability gaps, supply original vintages for annual testing, and let a substantially broader financial dataset face the same held-out test. The current quarterly numbers provide no evidence that its financial values improve ranking.

## Verdicts

Full and liquid changes are paired daily Rank IC versus the relevant baseline. A, C, F and G show 2020–2023. E uses the separate 2025–2026 short-history baseline. Counts of positive years use the full-universe paired delta.

| Dataset | Coverage and availability | Ranking verdict | Full delta [95% interval] | Liquid delta | Positive years |
| --- | --- | --- | --- | --- | --- |
| A. Adjusted returns, actions, metrics | Same-ISIN adjusted labels on exact nominal realization dates. 4.42M comparable 21-observation historical feature returns. | **REJECT** label substitution. Use price/action comparisons for QA. Vendor metric equivalence was incomplete. | −0.00204 [−0.00358, −0.00048] | −0.00125 | 1/4 |
| B. Liquid list and symbol history | Vendor monthly validity intervals overlap 1,697 scored sessions. Original distribution time unverified. | **REJECT** as a ranking input. Use as an independent membership check. | — | — | — |
| C. Quarterly sample | 132 symbols and 72,870 usable stock-days including 2019 and later years. First session strictly after recorded report date. | **REJECT** this sample. Candidate tied its shuffle and the financial fields received zero tree splits. Wider coverage needs a fresh test. | +0.00190 [−0.00035, +0.00425] | −0.00047 | 2/4 |
| D. Annual and BRSR | Original publication and revision dates unavailable. Fiscal definitions include calendar and irregular periods. | **NOT USABLE** for historical training. The strict `proxy_vintage` gate was not met. | — | — | — |
| E. Corporate announcements | 517,737 events starting 2024-02-01. Model uses events whose next open agrees under both timestamp interpretations. | **REJECT** for ranking on current evidence. Use dated metadata for monitoring with timing qualification. | −0.00127 [−0.00645, +0.00180] | +0.00154 | 1/2 |
| F. Index style features | Midcap 50 and NIFTY 500 with stock-specific exposures lagged by a session. | **REJECT** this construction. | −0.00395 [−0.00660, −0.00036] | −0.00249 | 0/4 |
| G. Raw exchange bars and delivery | Lagged NSE gap and range/turnover. BSE starts 2024-07-08 and was used for QA. | **REJECT** microstructure addition. Keep raw data for reconciliation. | +0.00121 [−0.00084, +0.00411] | −0.00325 | 1/4 |
| H. Ownership alternates and pilots | Ownership views repeat flat-source levels. Pilots cover 16 ticker strings in 2026. | **REJECT** redundant views and the latest snapshot. **NOT USABLE** pilot coverage for panel ranking. | — | — | — |
| I. Flows, open interest and PCR | No corresponding local filename or scanned schema field. | **NOT USABLE** until acquired and timestamped. | — | — | — |

Dataset facts and identifier tests are in the [inventory](docs/dataset_value/inventory.md) and [A–I findings](docs/dataset_value/findings.md).

## Baseline and basket results

The reproduction used the existing T1 walk-forward logic, 21-session embargo, realized-date purge, rebuilt VIX and ownership features, and selected tree counts. The saved tape contains 1,965,223 rows from 1,542 scored symbols over 1,713 exchange sessions, including 685,200 liquid rows and 51,800 rows without a nominal outcome. Predictions are ranked at basket formation before looking up future returns. The random draw starts from the same ticker-sorted universe in each comparison and uses seed 42 plus the date ordinal.

| Cohort | Daily Rank IC | 21-session Rank IC | Mean nominal decile spread |
| --- | ---: | ---: | ---: |
| Full | 0.08824 | 0.08087 | +1.86 pp |
| Liquid-400 | 0.06587 | 0.06504 | +1.73 pp |

| Cohort and missing-outcome rule | Top beats median, model / random | Top beats NIFTY 50, model / random | Top beats bottom, model / random |
| --- | --- | --- | --- |
| Full, complete legs | 17/22 / 19/21 | 15/21 / 11/20 | 1/1 / 4/8 |
| Liquid-400, complete legs | 38/55 / 38/55 | 35/55 / 27/53 | 26/42 / 18/42 |
| Full, observed members after formation | 67/81 / 76/81 | 56/79 / 49/79 | 55/81 / 35/81 |
| Liquid-400, observed members after formation | 60/81 / 58/81 | 50/79 / 41/79 | 51/81 / 40/81 |

The full complete-leg model’s single top-versus-bottom interval gives almost no information about its hit rate. The observed-member result keeps the originally selected names and averages the available outcomes. It is sensitive to missing outcomes and cannot be read as a realized portfolio return. NIFTY 50 has fewer comparable windows because both benchmark prices must be present. [T1 metrics](results/dataset_experiments/baseline.json) · [Full and liquid score tape](results/dataset_experiments/baseline_scores.parquet) · [Complete-leg results](results/dataset_experiments/basket_win_rate.json) · [Observed-member results](results/dataset_experiments/basket_win_rate_observed.json)

## Trials and controls

The formal screen contained **eight configurations**, four candidates and their four shuffles, yielding 16 cohort comparisons and 64 candidate/control annual fits. A also had eight matched nominal-label fits to separate label choice from training-sample loss. The same eight configurations were executed twice to correct random basket pairing and capture split counts. All IC and spread results replicated exactly. The separate E study used three configurations including its matched T1 baseline, two cohorts and two folds, for 12 fits. Preliminary baseline, inventory and feature-building retries are described in the reproduction notes.

A's shuffled adjustment changed liquid IC by −0.00279 and G's shuffled microstructure changed it by −0.002016. Both exceed the preset absolute 0.002 gate. Their paired intervals contain zero. The remaining tested controls cleared the magnitude gate, but C exactly matched its shuffle and the model never split on a quarterly field. The E liquid shuffled value also crossed that magnitude at −0.00248 against its own baseline, with an interval including zero. Review of same-row comparisons, exact preceding-session checks, missingness-preserving permutations and split counts found no demonstrated temporal leak in these trials. Control sensitivity and the inability to prove original timing in several sources prevent a positive ranking claim.

On the same training-eligible rows, A’s full adjusted-label IC was 0.07956 versus 0.07965 from nominal-label training. Liquid adjusted-label IC was 0.05850 versus 0.05793. Against original labels, the paired fit-level comparison was 0.07413 versus 0.07456 full and 0.05642 versus 0.05588 liquid. On quarterly-covered rows, the gain was +0.00292 full and +0.00249 liquid with intervals crossing zero, and candidate and shuffle were identical on those rows. No eligible model advanced to the late ranking comparison, multi-seed recommendation, costed portfolio simulation or production feature flag. [All variant metrics and baskets](docs/dataset_value/trials.md) · [Preregistration](docs/dataset_value/preregistration.md)

## Corporate-action extremes and survivorship

There were 9,354 nominal forward-return outliers under the fixed +100% or −50% thresholds. They comprise 3,137 upward and 6,217 downward rows. Nine matched a bonus inside the realization window and fell below the thresholds when adjusted. Twenty matched rights issues and remained extreme. Zero matched splits or demergers in their forward windows. The 9,325 rows without a matched structural action split into 8,741 verified adjusted returns that remained extreme, 117 that fell below the thresholds, and 467 without a verified adjusted return. These are stock-date counts. A missing structural match does not establish a genuine price move. [Classification summary](results/dataset_experiments/diagnostic_actions.json) · [Derived stock-date file](data/derived/canonical_nominal_extremes.parquet)

The monthly vendor list overlaps the daily liquid-400 by an average 364.8 names. The panel’s rolling median and eligibility filters and the vendor’s longer turnover average and monthly schedule have different mechanics. An ex-post exclusion of 539 ticker histories that stopped more than 60 calendar days before panel end reduces full IC from 0.08824 to 0.08629 and liquid IC from 0.06587 to 0.06509. Observed-member top-versus-bottom wins change from 55/81 to 53/81 full and from 51/81 to 52/81 liquid. The annual disappearance counts and last labeled returns are saved alongside the sensitivity. [Membership and attrition analysis](results/dataset_experiments/diagnostic_liquidity_attrition.json)

## What to acquire next

1. **Original quarterly and annual release vintages and date-valid security identifiers.** Highest immediate value for proving financial feature availability and reaching adequate sample size. Test first-vintage fields on matched covered rows and the full panel with a new untouched evaluation window.
2. **Daily FII/DII flows with release and revision timestamps.** Highest-priority missing market-wide input. Evaluate regime interactions with stock-level beta and liquidity, using only flows released before the score session.
3. **Stock-level F&O open interest with dated contracts and expiry history.** Potential expansion for the covered liquid cohort. Compare expiry-aware OI and price changes with identical covered-row baselines and carry the signal through costs.
4. **Daily put-call ratios with underlying and expiry definitions.** Test expiry-aware stock-level options signals where coverage allows. For market-only PCR, restrict the ranking experiment to interactions with stock-specific exposures.
5. **Verified corporate-action vintages and final trade/exit evidence.** Potential to resolve data-quality and tradability gaps. Reconcile action and delisting events by ISIN before treating any missing exit as a labeled gain or loss.

## Dashboard

Display basket outcome policy, counts, sample period and the seeded comparator together. Surface matched corporate-action candidates, ticker history and monthly-vendor versus daily-panel membership differences with source dates. For announcements, display verifiable source metadata and clearly qualify timezone ambiguity. Keep backfilled flags and AI-derived summaries out of historical risk evaluation. Financial vintages, simulated attrition and category-event estimates need their research or source-quality labels before dashboard use.

The offline suite passed 64 tests. SHA-256 verification compared all 548 protected files and found zero changes. See the [offline commands and artifact index](docs/dataset_value/reproduction.md) and [protected-file verification](results/dataset_experiments/protected-verification.log).
