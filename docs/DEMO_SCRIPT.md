# Five-minute StockReason demo

This script uses the built bundle with rankings dated 23 Nov 2026. The saved pilot price and headline archives end 07 Sep 2026. Dates and figures below come from `data/derived/dashboard/`. If you rebuild with new research evidence, regenerate the figures before using the script.

**0:00–0:45 · Overview.** “StockReason orders Indian equities by relative position over the next 21 trading sessions. This is a research preview.” Point to the as-of date and stale chip. Open the freshness disclosure. The selected daily snapshot has 1,287 stocks, with 400 in the liquid cohort. The two mean Rank IC figures are 0.088 and 0.066. Open the definition next to Rank IC.

**0:45–1:35 · Rankings.** Switch to Liquid 400. Select Q5, sort by 20-day volatility and copy the view URL. Reopen it and show that the cohort, filters and ordering persist. Explain that each row carries an exact snapshot date and that the rank-change comparison uses the same cohort 21 sessions earlier.

**1:35–2:20 · Stock detail.** Use Ctrl/Cmd+K and search for **ICICIBANK**, a symbol present in the liquid and pilot data. Change the chart range, then inspect a rebalance date. Show adjusted close, its separately plotted rank, and the descriptive profile. Open the risk tab and point to the interval’s 2026-09-07 reference date. Open News & sentiment and read the dated pilot boundary.

**2:20–3:50 · Evidence.** Read the two annual bar series, switch quintiles to deciles, and open the return aggregation note. The full model’s top decile beat its bottom decile in 55 of 81 observed-member windows versus 35 of 81 for the seeded random comparison. Liquid results were 51 of 81 versus 40 of 81. Open the outcome policy and point out the much smaller complete-leg full sample. Finish at the highlighted T1 model comparison.

**3:50–5:00 · Limits.** Review the data funnel and feature coverage. The registry has 80 names, 68 match physical columns and T1 uses 58 base and extra inputs. The audit found 20 issues, with 14 fixed and 6 partial in the repair report. The additional data investigation recorded 8 candidate/control configurations; no contender reached adoption.

## Examiner Q&A

**Why rank instead of estimating price?** The archived No-Change result had ₹103.40 mean absolute error. The lowest model MAE in that replay was ₹103.41. Rank IC directly measures whether a research screen put relative winners ahead of relative losers.

**What does a basket win mean?** The saved top decile’s arithmetic mean nominal outcome was larger than the bottom decile’s for that formation date. The seeded comparator draws disjoint equal-weight deciles from the same cohort. These are simulated close-to-close outcomes with incomplete exits disclosed and no trading costs or fills.

**How did the project control leakage?** The saved evidence uses expanding annual folds, a 21-session embargo and a check that training labels are realized before the fold. Ownership and market inputs were rebuilt with dated availability. Extra-data comparisons included same-date shuffled controls and a frozen early selection rule.

**What did the audit find?** Report the 20 findings and the 6 partial items. Point to original data/model lineage, executable portfolio evidence, deployment reproduction and retired presentation scope. The research screen shows both the date and source for its numbers.

**What would you do with more data?** Acquire original filing vintages and a dated BSE scrip-to-ISIN crosswalk. Then test a larger verified sample on matched covered rows, both universes and an untouched evaluation window.
