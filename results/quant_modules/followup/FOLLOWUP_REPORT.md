# StockReason quantitative follow-up

13 Dec 2026 · Offline research and integration prototypes

## Decisions

| Module | Decision | Evidence |
| --- | --- | --- |
| Delivery | Approved for a private integration review | The original model settings and benchmark matched the frozen checksums. The prototype emits settlement delivery share forecasts. Existing evidence showed 24.72% lower probability error than calibrated persistence. |
| Pairwise volatility ranking | Approved for a private integration review | The original model settings and benchmark matched the frozen checksums. The saved risk model ordered 69.94% of future-volatility pairs correctly, versus 69.01% for the strongest trailing baseline. |
| Liquidity | Keep in research | Selecting the cutoff on 2023 alone improved historical flip F1, but macro-F1 and detection of new high-impact states fell. |
| Downside floor | Keep in research | The raw quantile met the descriptive historical gates. The rolling and static variants did not. Each result was inspected retrospectively and needs a forward check. |
| Overnight gap risk | Research pass. Keep alerts off | All frozen gates passed, but the selected threshold caught just 3.65% of new adverse gaps. |
| Filing materiality | Data review only | Original attachment availability and the dates of later annotations need validation. |

Market beta stays in the research appendix. The market-driven R² result stays out of the dashboard. Portfolio results support a descriptive diversification comparison, with the small samples and errors disclosed. The dashboard and its publication pointer stayed unchanged.

## Locked delivery and volatility prototypes

The checksum lock covers the shared training and evaluation code, the delivery and pairwise modules, and their original result files. The prototype refits each original model recipe against the frozen training split and scores the 11 Dec snapshot using the archived features with causal verification. The labels use settlement delivery share. They make no claim about who placed a trade. The volatility prototype provides daily root-mean-square return forecasts and an ordering by expected trading variability.

The initial checks produced 1,273 delivery rows and 1,236 stock-volatility rows. Liquidity and downside research scores were also written to timestamped local receipts before their outcomes were available. The score date and the actual receipt time are both saved. The post-October diagnostic below used saved outcomes from before the receipt and remains separate from the forward record.

## Liquidity threshold

The 2023-only search chose **0.70**, with 31 eligible thresholds. On calibration, its overall macro-F1 was **0.778**, above the measured persistence floor of **0.776**. The cutoff was fixed before evaluating the other dates.

| Scoring period | Flip F1, 0.50 → 0.70 | Overall macro-F1, 0.50 → 0.70 | New high-impact state recall, 0.50 → 0.70 |
| --- | ---: | ---: | ---: |
| 2024–23 Oct 2026, 698 sessions | 0.451 → 0.488 | 0.753 → 0.707 | 20.09% → 7.30% |
| 26 Oct–11 Nov 2026, 13 sessions | 0.585 → 0.691 | 0.821 → 0.823 | 18.03% → 3.86% |

Historical persistence macro-F1 was **0.756**. The chosen cutoff caught more returns to the low-impact state and missed more new high-impact states. The 13 post-October dates rely on saved outcomes and overlap on their 21-session windows. They provide descriptive evidence only.

## Downside floor ablation

The quantile estimator and fit were held fixed. The same observations and trailing-volatility quartiles were used for every comparison. Each rolling residual’s realization date had to be strictly earlier than the scoring date. For the 11 Dec floor the last residual used came from the 9 Nov scoring date.

| Floor | Historical coverage | Q1 | Q2 | Q3 | Q4 | Pinball loss | Mean downside width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw quantile | **89.62%** | 88.06% | 89.04% | 90.45% | 92.15% | **0.01975** | **12.78%** |
| Static additive | 83.21% | 79.37% | 82.57% | 85.23% | 88.12% | 0.02067 | 10.07% |
| Static volatility scaled | 82.59% | 82.06% | 82.23% | 82.95% | 83.61% | 0.02080 | 9.63% |
| Rolling volatility scaled | 87.37% | 85.39% | 86.87% | 88.56% | 89.92% | 0.02099 | 12.53% |
| HAR Normal | 94.67% | 95.18% | 94.05% | 94.39% | 95.25% | 0.02045 | 16.03% |
| Trailing-volatility Normal | 91.45% | 86.37% | 90.89% | 94.36% | 97.02% | 0.02036 | 14.46% |

Static scaling narrowed the differences across quartiles while reducing overall coverage. Rolling scaling improved coverage compared with static corrections, but still missed the target. The raw estimate was the strongest on the inspected 698-day period. On the 13 dates after 23 Oct, raw coverage was **95.18%**, additive **91.39%**, static scaled **91.06%**, and rolling scaled **94.06%**. All variants use the same 21-session target. The post-October sample covers a shorter evaluation period and has strongly overlapping outcomes. It offers no basis to adopt one variant.

## Overnight gap benchmark

The protocol was committed before any gap test results were viewed. An event was a next-session open at least 2% below the exchange's previous-close reference. The benchmark required adjacent exchange sessions, an unchanged known security identifier and a valid quote. It excluded recorded ex-date outcomes. The end-of-day model used no next-session prices as features. This research compares price gaps and does not estimate fills. The 2024–20 Nov 2026 test had **862,394 stock-dates across 718 sessions**. The event rate was **2.28%**.

| Estimator | ROC-AUC | Average precision | F1 at calibrated cutoff | Skill vs calibrated persistence | Recall on new adverse gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | **0.6972** | **0.0816** | **0.0985** | **+4.05%** | **3.65%** |
| Logistic | 0.6335 | 0.0538 | 0.0678 | +3.05% | 2.18% |
| Calibrated persistence | 0.5292 | 0.0274 | 0.0799 | 0.00% | 0.00% |
| Training prevalence | 0.5000 | 0.0228 | 0.0446 | +0.41% | 100.00% |

The prevalence baseline alerts on every row at its selected threshold. The risk model's top 5% scores had **8.41% precision** and **18.43% recall**. Its **0.13** alert threshold passed the frozen research gate and still missed most new gap events.

## Filing data readiness

The local announcement archive contains **517,737 rows** for **2,528 symbols** from 1 Feb 2024 through 24 Nov 2026. Every row has broadcast and dissemination fields, and **511,958** rows have an attachment link. The export's stored timestamps do not include a time-zone offset. Only **8,670** rows have an AI summary and **9,124** have a flag check date. A filing announcement date does not establish when a later summary or flag became available. Define and freeze a dated materiality label after auditing document availability and annotation timing. The pre-2024 training split used for the OHLCV model cannot apply to this archive.

## Reproduction

Run from the StockReason root with the existing virtual environment. Use a private output directory for the dated per-stock receipts.

```sh
.venv/bin/python scripts/quant_followup/overnight_gap.py --output /tmp/stockreason-quant/overnight_gap.json
.venv/bin/python scripts/quant_followup/calibration_review.py liquidity --output /tmp/stockreason-quant
.venv/bin/python scripts/quant_followup/calibration_review.py downside --output /tmp/stockreason-quant
.venv/bin/python scripts/quant_followup/locked_prototype.py delivery --output /tmp/stockreason-quant
.venv/bin/python scripts/quant_followup/locked_prototype.py risk --output /tmp/stockreason-quant
```
