# StockReason liquidity and downside accuracy review

13 Dec 2026

**Liquidity improved on the historical probability test. The downside challenger did not improve on the existing floor. Neither has a completed unseen outcome window yet.** Both challengers and their baselines were frozen and recorded from the 11 Dec accepted snapshot for forward comparison.

## Liquidity

The challenger adds trailing impact measures over 5, 21 and 63 trading sessions plus changes between those windows. The original target, training rows and model settings were held fixed.

| Forecast | Brier loss ↓ | ROC-AUC ↑ | Average precision ↑ | Flip F1 ↑ | New high-impact recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original LightGBM | 0.109453 | 0.8727 | 0.6995 | 0.4512 | 20.09% |
| Challenger | **0.102002** | **0.8884** | **0.7274** | 0.4533 | 15.51% |
| Logistic regression | 0.153766 | 0.7016 | 0.4947 | **0.4612** | **21.86%** |
| Calibrated persistence | 0.136324 | 0.7549 | 0.4611 | 0.0000 | 0.00% |
| Hard persistence | 0.163078 | 0.7549 | 0.4611 | 0.0000 | 0.00% |

On **820,057** matched outcomes over **698** scoring sessions, the challenger reduced Brier loss by **6.81%** versus original LightGBM and **25.18%** versus calibrated persistence. It caught fewer new high-impact states at the fixed 0.50 cutoff, and logistic regression still had higher flip F1. Keep the challenger as a probability comparison. It has no evidence for replacing an alert threshold. On the separate 13 previously seen dates from 26 Oct to 11 Nov, Brier loss improved from 0.08449 to 0.07720, while new high-impact recall again fell. Those 13 dates overlap heavily.

## Downside floor

The challenger trains the same 10th-percentile model on volatility-scaled returns and translates its output back to a nominal return. No conformal shift was applied. A lower pinball loss means better estimates of the lower tail. The width measures the average distance of the floor below zero.

| Forecast | Pinball loss ↓ | Coverage | Q1 | Q2 | Q3 | Q4 | Mean width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original raw floor | **0.019754** | 89.62% | 88.06% | 89.04% | 90.45% | 92.15% | 12.78% |
| Volatility-scaled challenger | 0.019759 | 89.56% | 88.00% | 88.91% | 90.41% | 92.15% | 12.75% |
| HAR Normal | 0.020450 | 94.67% | 95.18% | 94.05% | 94.39% | 95.25% | 16.03% |
| Trailing 60-session volatility Normal | 0.020357 | 91.45% | 86.37% | 90.89% | 94.36% | 97.02% | 14.46% |

On **795,704** matched outcomes, both LightGBM floors had lower pinball loss than the two parametric baselines. The challenger was marginally worse than the raw floor on the primary loss while making the floor only 0.03 percentage points narrower. The original is still the stronger historical default. On the small previously seen post-October sample, the candidate marginally reduced pinball loss but covered 95.26% of rows, above the intended 90%.

## Unseen evidence

The 2023 calibration and 2024–2026 historical dates had already been inspected. The report keeps those outcomes separate from forward evaluation. The prospective receipt saved predictions from the **11 Dec** feature session before the 21-session outcomes were available. It includes **1,273 liquidity** and **1,236 downside** rows with paired baselines. The ledger reports **zero matured, non-overlapping windows**. It requires at least six for an initial promotion review. The first matured window will give an early observation only.

The worker reads accepted local snapshots and waits for exact session alignment. It excludes missing realized outcomes from matched metrics and reports the number missing. Returns use the existing nominal close-to-close definition. No variant changes the private or public dashboard. The other five risk modules remain at their prior benchmark stage.

- [Frozen protocol](PROTOCOL.md)
- [All liquidity metrics](liquidity.json)
- [All downside metrics](downside.json)
- [Prospective outcome status](forward_status.json)
