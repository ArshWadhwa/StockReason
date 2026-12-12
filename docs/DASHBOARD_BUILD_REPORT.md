# StockReason dashboard build report

The dashboard is on `feat/dashboard-v2`, based on `research/dataset-value` at `f7b275a`. The new app serves the 23 Nov 2026 saved snapshot with **1,287 full-universe scores and 400 liquid scores**. It retains the historic app under the explicit unlinked `/archive` route.

| Page | Completed behavior | Browser capture |
| --- | --- | --- |
| Overview | Current universe, two baseline Rank ICs, observed-member wins, ranked quintile distribution, top and bottom stocks and source freshness | [Desktop](dashboard/screenshots/01-overview.png), [360 px dark theme](dashboard/screenshots/07-overview-mobile-dark.png) |
| Rankings | Virtualized rows, sticky sortable header and symbol, quintile and text filters, shareable query string, column selection, CSV and keyboard navigation | [Rankings](dashboard/screenshots/02-rankings.png) |
| Stock detail | Date-aligned adjusted-close and rank plot, date scrubber, range controls, descriptive peer profile, rank history and saved pilot tabs | [Stock](dashboard/screenshots/03-stock.png) |
| Evidence | Annual IC chart, saved means, quintile and decile return reconstruction, paired basket counts, outcome policy and model comparison | [Annual IC](dashboard/screenshots/04-evidence.png), [Basket counts and model comparisons](dashboard/screenshots/08-evidence-baskets.png) |
| Risk | Current 20-day volatility, percentile-defined bands, extremes and reference-dated pilot intervals | [Risk](dashboard/screenshots/05-risk.png) |
| Methodology & Limits | Trading-session evaluation, feature coverage, unused-data verdicts, underperforming tests, repair history and glossary | [Methodology](dashboard/screenshots/06-methodology.png) |

## Implementation decisions

- Each cohort uses its own saved score. Symbol order breaks ties and Q5 marks the highest quintile. The bar chart computes its date-bucket means before averaging across dates.
- The basket headline uses the observed-member policy. Complete-leg and median comparisons stay in the disclosure, with the original counts. For the full cohort only one complete-leg strategy period supports its top-versus-bottom result.
- The compact bundle stores per-stock adjusted price and rebalance-rank series in one indexed SQLite file. The normal API startup streams integrity checks and the router reads only bundle data. The artifact contains 840,317 adjusted prices and 116,951 rank observations. The manifest links the snapshot to the 2026 T1 fold and its reconstructed 01 Dec 2025 fit date.
- Each of the 16 pilot names has a saved eligible 21-session interval from the existing risk module. The pilot prices and news end on 07 Sep 2026. The interval table uses its own reference dates. Product copy rules exclude 30 raw headline rows from display, while coverage dates retain the original archive cutoffs.
- At 360 px the header places the brand and utilities on one row and the cohort and freshness controls on the next. The browser run caught an overlap and invalid nesting in two metric popovers. The corrected layouts were rechecked. Calculated quintile label contrast ranges from 5.00:1 to 11.02:1 across both themes.
- The report lives in `docs/` under the brief’s allowed-output rule. The source map and demonstration script are beside it. Dependencies came from the existing offline Python environment and frontend `node_modules`.

## Not built and remaining limitations

- The ranking table omits optional per-row price sparklines, to keep table payload and rendering independent of price history. The Stock page provides the actual series.
- Rank-history connectors join saved rebalance or comparison observations and do not imply ranks are known on intervening dates. Data before a stock’s current symbol-and-series history is outside the adjusted price plot.
- The application uses dated local artifacts. The research snapshot is older than the stated freshness threshold on demo day. Missing observations remain unavailable, and pilot data cannot support a broad risk-interval or news claim.
- The basket comparison uses simulated nominal closes and available outcomes. It lacks verified fills, trading costs and complete economic exit data. It should be presented alongside the missing-outcome disclosure.
- The retained unlinked archive has its earlier research layout and API contracts. The v2 copy policy and parity checks cover the new dashboard and its versioned routes.

## Quality gates

| Gate | Result |
| --- | --- |
| Existing Python tests before this work | 64 passed on the committed starting branch |
| `sh scripts/check_offline.sh` | 83 Python tests passed, including 19 dashboard cases. TypeScript no-emit and Oxlint passed. |
| `node --test tests/dashboard_format.test.mjs` | Four formatter and percentile/quintile tests passed. |
| Vite production bundle and `tests/check_dashboard_bundle.py` | Built successfully. Eight compiled route chunks passed the product copy scan. |
| `node tests/dashboard_smoke.mjs` | Six routes checked in installed headless Chrome. The run exercised saved charts, cohort persistence, sorting, filters, virtual rows, keyboard search, pilot news, mobile width and dark theme. |
| Protected SHA-256 verification | 660 pre-existing files compared and zero changed. |

Python parity tests independently check both ranking cohorts, raw quote and feature joins, bucket aggregates over the full score tape, the saved basket policies, model metrics, archival pilot inputs, and representative stock and risk records. API fixtures also test missing and zero-row artifacts, changed upstream and derived hashes, and a 404 for unknown symbols. The [tested launch and build commands](DASHBOARD.md) use only local files and loopback services. See the [checksum seal](dashboard/protected.sha256) and [verification result](dashboard/protected-verification.txt).

The first data build identified an unfinished single-row DuckDB result and published an unavailable manifest. The corrected build consumes the query result before subsequent operations. Early browser runs also exposed selector assertions and markup issues. The build artifacts and captures reflect the corrected runs.
