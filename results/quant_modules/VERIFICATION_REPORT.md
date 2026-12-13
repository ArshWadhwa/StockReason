# Quantitative module verification

The canonical panel supplied all inputs. Training ends in 2022, calibration uses 2023, and the untouched evaluation starts in 2024. The split excludes the final full horizon before each boundary. Each model uses every fifth eligible training session. Results use matched observations with complete targets. No hyperparameter choices used test results.

| Module | Model score | Baseline score | Brier skill vs persistence | Transition or hard-pair lift | Verdict |
| --- | --- | --- | --- | --- | --- |
| liquidity_regime | 84.63% | 83.69% | 0.3288 | -15.03 pp on flips | FAIL |
| delivery_churn | 86.00% | 84.76% | 0.3623 | +24.69 pp on flips | PASS |
| downside_conformal_var | 83.21% | 94.67% | 0.4684 | 48.78% on flips vs 0% | FAIL |
| beta_regime | 63.13% | 62.30% | 0.3930 | +10.95 pp on flips | PASS |
| factor_r2_regime | 60.33% | 59.67% | 0.4053 | +36.97 pp on flips | PASS |
| pairwise_risk_ranking | 69.94% / τ 0.4002 | 69.01% | 0.3843 | +2.57 pp on hard pairs | PASS |
| portfolio_risk_budget | 82.35% to 96.00% coverage | Sample covariance and trailing history | 0.3561 to 0.6191 | 68.75% to 83.33% on flips vs 0% | FAIL |

## Interpretation and limits

- The full-horizon filters use the canonical exchange-session grid. Targets based on daily returns require each observation. Endpoint return uses today’s close as the denominator and the later close as the outcome.
- The market regression uses the dated NIFTY return. The canonical VIX and ownership fields are excluded because their historical availability could not be established from the panel alone. Liquid 400 uses the trailing 60-session median traded value and requires complete history. Delivery zeros are excluded from delivery windows because the file cannot distinguish true zero delivery from unavailable delivery.
- Price and return observations come from the saved panel. Unverified corporate-action effects and securities missing from the historical roster can affect the measured results. Portfolio results use equal weights on daily returns, with no fees, market impact or fills. The top-ranked basket uses trailing 21-session momentum. A portfolio with a missing outcome is counted and excluded without replacing constituents.
- Volatility is daily root-mean-square return. The VaR floor refers to the complete 21-session return. Floor width is the downside distance from zero. The one-sided conformal order statistic uses the 2023 calibration data. Overlapping market observations and regime drift limit the coverage claim to an empirical evaluation.
- A regime passes only if it beats every reported baseline on Brier loss and transition accuracy and matches or beats each on overall accuracy. VaR requires 89–91% overall coverage, 85–95% in each volatility quartile, lower pinball loss than both parametric baselines and a mean floor width at most the HAR width. Risk ranking requires better pairwise accuracy, hard-pair accuracy and Kendall tau than each baseline. The portfolio requires each size and formation rule to reach 85–92% for its 90% budget and to beat both baselines on MAE, RMSE and QLIKE. Continuous modules also require positive Brier skill and nonzero transition accuracy on their separately defined risk events.
- A positive Brier skill score means the estimated event probabilities had lower squared error than hard persistence. PR-AUC is average precision. Simulated pair selection is seeded and prediction ties receive half credit. Days are averaged equally.

## liquidity_regime

- Train from 2010-02-03 through 2022-12-01, 3,186 sessions and 3,060,026 stock-dates.
- Calibration from 2023-01-02 through 2023-11-29, 225 sessions and 250,902 stock-dates.
- Test from 2024-01-01 through 2026-10-23, 698 sessions and 820,057 stock-dates.

Full cohort

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 820057 | 84.63% | 0.8727 | 0.6995 | 92.97% / 21.83% | 0.7530 | 0.1095 | 0.3288 | 38.75% |
| persistence | 820057 | 83.69% | 0.7550 | 0.4611 | 58.03% / 13.62% | 0.7559 | 0.1631 | 0.0000 | 0.00% |
| logistic | 820057 | 79.51% | 0.7016 | 0.4947 | 80.31% / 18.85% | 0.6516 | 0.1538 | 0.0571 | 53.77% |


[Complete metrics and matched sample details](liquidity_regime.json)

## delivery_churn

- Train from 2010-02-01 through 2022-12-01, 3,188 sessions and 3,060,931 stock-dates.
- Calibration from 2023-01-02 through 2023-11-29, 225 sessions and 251,101 stock-dates.
- Test from 2024-01-01 through 2026-10-23, 698 sessions and 820,886 stock-dates.

Full cohort

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 820886 | 86.00% | 0.9192 | 0.7928 | 95.25% / 19.75% | 0.8086 | 0.0972 | 0.3623 | 24.69% |
| persistence | 820886 | 84.76% | 0.7953 | 0.5460 | 65.65% / 13.61% | 0.7932 | 0.1524 | 0.0000 | 0.00% |
| calibrated_persistence | 820886 | 84.76% | 0.7953 | 0.5460 | 65.65% / 13.61% | 0.7932 | 0.1291 | 0.1528 | 0.00% |

Churn breakouts using Current volume ratio >= 2 and low forward delivery. Observed 54,258, flagged 54,262, matched 49,422.


[Complete metrics and matched sample details](delivery_churn.json)

## downside_conformal_var

- Train from 2010-04-01 through 2022-12-01, 3,147 sessions and 2,859,030 stock-dates.
- Calibration from 2023-01-02 through 2023-11-29, 225 sessions and 245,696 stock-dates.
- Test from 2024-01-01 through 2026-10-23, 698 sessions and 795,704 stock-dates.

| Floor | Coverage | Q1 | Q2 | Q3 | Q4 | Pinball | Mean width | Median width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 83.21% | 79.37% | 82.57% | 85.23% | 88.12% | 0.0207 | 10.07% | 9.74% |
| har_normal | 94.67% | 95.18% | 94.05% | 94.39% | 95.25% | 0.0204 | 16.03% | 15.19% |
| vol60_normal | 91.45% | 86.37% | 90.89% | 94.36% | 97.02% | 0.0204 | 14.46% | 13.80% |

[Complete metrics and matched sample details](downside_conformal_var.json)

## beta_regime

- Train from 2010-08-06 through 2022-10-04, 906 sessions and 881,935 stock-dates.
- Calibration from 2023-01-02 through 2023-08-14, 153 sessions and 165,175 stock-dates.
- Test from 2024-08-14 through 2026-08-25, 384 sessions and 428,927 stock-dates.

Full cohort

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 428927 | 63.13% | 0.6827 | 0.6636 | 76.57% / 7.56% | 0.6278 | 0.2289 | 0.3930 | 26.22% |
| persistence | 428927 | 62.30% | 0.6222 | 0.5808 | 66.70% / 6.58% | 0.6213 | 0.3770 | 0.0000 | 0.00% |
| vasicek | 428927 | 58.51% | 0.5836 | 0.5539 | 68.62% / 6.77% | 0.5785 | 0.4149 | -0.1004 | 15.27% |

Liquid 400

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 151626 | 66.31% | 0.7025 | 0.7281 | 81.68% / 7.18% | 0.6424 | 0.2176 | 0.3770 | 24.56% |
| persistence | 151626 | 65.07% | 0.6392 | 0.6507 | 72.42% / 6.37% | 0.6401 | 0.3493 | 0.0000 | 0.00% |
| vasicek | 151626 | 60.89% | 0.5900 | 0.6183 | 73.12% / 6.43% | 0.5893 | 0.3911 | -0.1195 | 16.40% |

Defensive/aggressive tails

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 302056 | 66.71% | 0.7289 | 0.7114 | 81.79% / 7.98% | 0.6636 | 0.2109 | 0.3800 | 28.52% |
| persistence | 302056 | 65.99% | 0.6586 | 0.6136 | 74.25% / 7.25% | 0.6582 | 0.3401 | 0.0000 | 0.00% |
| vasicek | 302056 | 61.39% | 0.6112 | 0.5778 | 74.11% / 7.23% | 0.6077 | 0.3861 | -0.1351 | 15.21% |

Liquid tails

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 104821 | 70.83% | 0.7530 | 0.7847 | 86.76% / 7.34% | 0.6850 | 0.1933 | 0.3631 | 27.92% |
| persistence | 104821 | 69.65% | 0.6831 | 0.7017 | 81.36% / 6.88% | 0.6841 | 0.3035 | 0.0000 | 0.00% |
| vasicek | 104821 | 64.72% | 0.6237 | 0.6604 | 82.54% / 6.98% | 0.6251 | 0.3528 | -0.1622 | 16.76% |

Model Brier skill against Vasicek shrinkage was 0.4484 in the full universe and 0.4435 in Liquid 400.


[Complete metrics and matched sample details](beta_regime.json)

## factor_r2_regime

- Train from 2010-08-06 through 2022-10-04, 906 sessions and 881,935 stock-dates.
- Calibration from 2023-01-02 through 2023-08-14, 153 sessions and 165,175 stock-dates.
- Test from 2024-08-14 through 2026-08-25, 384 sessions and 428,927 stock-dates.

Full cohort

| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| model | 428927 | 60.33% | 0.6490 | 0.6687 | 86.87% / 8.44% | 0.6000 | 0.2398 | 0.4053 | 36.97% |
| persistence | 428927 | 59.67% | 0.5935 | 0.5684 | 65.43% / 6.35% | 0.5902 | 0.4033 | 0.0000 | 0.00% |
| calibrated_persistence | 428927 | 59.67% | 0.5935 | 0.5684 | 65.43% / 6.35% | 0.5902 | 0.2406 | 0.4034 | 0.00% |


[Complete metrics and matched sample details](factor_r2_regime.json)

## pairwise_risk_ranking

- Train from 2010-04-01 through 2022-12-01, 3,147 sessions and 2,859,030 stock-dates.
- Calibration from 2023-01-02 through 2023-11-29, 225 sessions and 245,696 stock-dates.
- Test from 2024-01-01 through 2026-10-23, 698 sessions and 795,704 stock-dates.

| Target | Estimator | Pair accuracy | Hard pair accuracy | Mean Kendall tau |
| --- | --- | ---: | ---: | ---: |
| risk_metrics | model | 69.94% | 58.50% | 0.4002 |
| risk_metrics | vol20 | 66.72% | 54.56% | 0.3343 |
| risk_metrics | vol60 | 69.01% | 55.93% | 0.3805 |
| risk_metrics | har_rv | 67.01% | 54.76% | 0.3401 |
| return_metrics | return_model | 49.90% | 49.73% | -0.0026 |
| drawdown_metrics | drawdown_model | 64.69% | 55.64% | 0.2927 |
| drawdown_metrics | vol20 | 62.32% | 52.89% | 0.2455 |
| drawdown_metrics | vol60 | 64.30% | 54.34% | 0.2846 |
| drawdown_metrics | har_rv | 62.58% | 53.14% | 0.2497 |

[Complete metrics and matched sample details](pairwise_risk_ranking.json)

## portfolio_risk_budget

| Portfolio | Estimator | Windows | MAE | RMSE | QLIKE | 85% budget | 90% budget | Single-stock MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_equal_weight_10 | model | 34 | 0.41% | 0.48% | 0.2441 | 82.35% | 82.35% | 0.77% |
| random_equal_weight_10 | sample | 34 | 0.38% | 0.46% | 0.2580 | 91.18% | 91.18% | — |
| random_equal_weight_10 | naive | 34 | 0.44% | 0.52% | 0.3237 | 88.24% | 88.24% | — |
| random_equal_weight_15 | model | 31 | 0.36% | 0.44% | 0.2440 | 87.10% | 87.10% | 0.83% |
| random_equal_weight_15 | sample | 31 | 0.33% | 0.42% | 0.2347 | 90.32% | 90.32% | — |
| random_equal_weight_15 | naive | 31 | 0.38% | 0.46% | 0.2640 | 90.32% | 90.32% | — |
| random_equal_weight_25 | model | 27 | 0.39% | 0.49% | 0.2884 | 85.19% | 85.19% | 0.77% |
| random_equal_weight_25 | sample | 27 | 0.37% | 0.48% | 0.2867 | 85.19% | 85.19% | — |
| random_equal_weight_25 | naive | 27 | 0.41% | 0.50% | 0.3333 | 85.19% | 85.19% | — |
| top_ranked_10 | model | 25 | 0.59% | 0.89% | 0.3977 | 96.00% | 96.00% | 1.06% |
| top_ranked_10 | sample | 25 | 0.59% | 0.91% | 0.3964 | 96.00% | 96.00% | — |
| top_ranked_10 | naive | 25 | 0.57% | 0.92% | 0.4642 | 88.00% | 88.00% | — |
| top_ranked_15 | model | 24 | 0.53% | 0.74% | 0.3969 | 91.67% | — | 1.03% |
| top_ranked_15 | sample | 24 | 0.54% | 0.76% | 0.3940 | 91.67% | — | — |
| top_ranked_15 | naive | 24 | 0.57% | 0.77% | 0.4390 | 87.50% | — | — |
| top_ranked_25 | model | 22 | 0.50% | 0.64% | 0.3771 | 90.91% | — | 0.97% |
| top_ranked_25 | sample | 22 | 0.50% | 0.66% | 0.3799 | 90.91% | — | — |
| top_ranked_25 | naive | 22 | 0.54% | 0.68% | 0.4364 | 86.36% | — | — |

[Complete metrics and matched sample details](portfolio_risk_budget.json)

## Event metrics for the continuous forecasts

These comparisons use a common risk threshold learned on training data. The event probability mapping uses the calibration period.

| Event | Forecast | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier skill | Transition accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low 21-session return | persistence | 86.49% | 0.5112 | 0.0780 | 10.90% / 7.17% | 0.5114 | 0.0000 | 0.00% |
| Low 21-session return | model | 92.36% | 0.6103 | 0.1016 | 10.44% / 6.87% | 0.4814 | 0.4684 | 48.78% |
| Low 21-session return | har_normal | 92.40% | 0.6073 | 0.1103 | 14.05% / 9.24% | 0.4805 | 0.4716 | 49.03% |
| Low 21-session return | vol60_normal | 92.39% | 0.6005 | 0.1044 | 13.47% / 8.87% | 0.4805 | 0.4721 | 49.03% |
| High stock volatility | persistence | 68.04% | 0.6835 | 0.5730 | 72.06% / 8.08% | 0.6797 | 0.0000 | 0.00% |
| High stock volatility | model | 69.19% | 0.7727 | 0.7189 | 86.75% / 9.72% | 0.6709 | 0.3843 | 37.52% |
| High stock volatility | vol20 | 64.87% | 0.7318 | 0.6664 | 77.87% / 8.73% | 0.6048 | 0.3254 | 42.04% |
| High stock volatility | vol60 | 67.11% | 0.7484 | 0.6794 | 80.16% / 8.98% | 0.6459 | 0.3522 | 33.27% |
| High stock volatility | har_rv | 64.68% | 0.7363 | 0.6728 | 79.24% / 8.88% | 0.5974 | 0.3219 | 43.60% |
| random_equal_weight_10 | persistence | 38.24% | 0.4121 | 0.3478 | 50.00% / 7.69% | 0.3818 | 0.0000 | 0.00% |
| random_equal_weight_10 | model | 61.76% | 0.3956 | 0.3693 | 50.00% / 7.69% | 0.3818 | 0.5635 | 71.43% |
| random_equal_weight_10 | sample | 61.76% | 0.3333 | 0.3766 | 50.00% / 7.69% | 0.3818 | 0.5633 | 71.43% |
| random_equal_weight_10 | naive | 61.76% | 0.4579 | 0.4383 | 50.00% / 7.69% | 0.3818 | 0.5635 | 71.43% |
| random_equal_weight_15 | persistence | 54.84% | 0.5791 | 0.4631 | 100.00% / 15.38% | 0.5441 | 0.0000 | 0.00% |
| random_equal_weight_15 | model | 58.06% | 0.6496 | 0.7027 | 100.00% / 15.38% | 0.3673 | 0.3561 | 78.57% |
| random_equal_weight_15 | sample | 58.06% | 0.6752 | 0.6443 | 100.00% / 15.38% | 0.3673 | 0.3579 | 78.57% |
| random_equal_weight_15 | naive | 58.06% | 0.5470 | 0.4684 | 50.00% / 7.69% | 0.3673 | 0.3566 | 78.57% |
| random_equal_weight_25 | persistence | 40.74% | 0.4265 | 0.3414 | 50.00% / 10.00% | 0.4066 | 0.0000 | 0.00% |
| random_equal_weight_25 | model | 62.96% | 0.5235 | 0.4868 | 50.00% / 10.00% | 0.3864 | 0.4831 | 68.75% |
| random_equal_weight_25 | sample | 62.96% | 0.4294 | 0.3608 | 0.00% / 0.00% | 0.3864 | 0.4831 | 68.75% |
| random_equal_weight_25 | naive | 62.96% | 0.5353 | 0.4494 | 50.00% / 10.00% | 0.3864 | 0.4831 | 68.75% |
| top_ranked_10 | persistence | 36.00% | 0.3896 | 0.3944 | 100.00% / 18.18% | 0.3333 | 0.0000 | 0.00% |
| top_ranked_10 | model | 56.00% | 0.6688 | 0.6994 | 100.00% / 18.18% | 0.3590 | 0.6003 | 75.00% |
| top_ranked_10 | sample | 56.00% | 0.5649 | 0.5510 | 50.00% / 9.09% | 0.3590 | 0.5986 | 75.00% |
| top_ranked_10 | naive | 56.00% | 0.4351 | 0.4979 | 50.00% / 9.09% | 0.3590 | 0.5974 | 75.00% |
| top_ranked_15 | persistence | 29.17% | 0.3214 | 0.3554 | 100.00% / 20.00% | 0.2804 | 0.0000 | 0.00% |
| top_ranked_15 | model | 58.33% | 0.6071 | 0.6037 | 50.00% / 10.00% | 0.3684 | 0.6191 | 70.59% |
| top_ranked_15 | sample | 58.33% | 0.5000 | 0.5118 | 50.00% / 10.00% | 0.3684 | 0.6185 | 70.59% |
| top_ranked_15 | naive | 58.33% | 0.4143 | 0.4793 | 50.00% / 10.00% | 0.3684 | 0.6180 | 70.59% |
| top_ranked_25 | persistence | 45.45% | 0.5043 | 0.4112 | 100.00% / 22.22% | 0.4359 | 0.0000 | 0.00% |
| top_ranked_25 | model | 59.09% | 0.6838 | 0.6430 | 50.00% / 11.11% | 0.3714 | 0.5128 | 83.33% |
| top_ranked_25 | sample | 59.09% | 0.5983 | 0.5311 | 50.00% / 11.11% | 0.3714 | 0.5123 | 83.33% |
| top_ranked_25 | naive | 59.09% | 0.4786 | 0.5008 | 50.00% / 11.11% | 0.3714 | 0.5111 | 83.33% |

## Dashboard recommendation

The following modules cleared the reported gates and qualify for a separate dashboard integration review. delivery_churn, beta_regime, factor_r2_regime, pairwise_risk_ranking.
