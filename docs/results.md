# StockReason archived benchmark replay

Generated with `python scripts/archive_benchmark_report.py`. The superseded report is preserved at `docs/archive/results-before-audit.md`.

The archived prediction tape has **836,297 rows and 104 columns**.
These are archived close-to-close results for a different artifact than the serving regressors.

| Archived model ID | Cohort | Rows | MAPE | INR MAE | Signed accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| `no_change` | All archived rows | 836,297 | 8.7648% | ₹103.40 | 0.15% |
| `hist_mean` | All archived rows | 836,297 | 9.0599% | ₹105.43 | 46.75% |
| `hist_median` | All archived rows | 836,297 | 8.7665% | ₹103.41 | 46.75% |
| `hier_shrinkage` | All archived rows | 836,297 | 8.7699% | ₹103.48 | 50.13% |
| `Ablation_F0` | All archived rows | 836,297 | 8.7598% | ₹103.63 | 51.33% |
| `Ablation_F0_F1` | All archived rows | 836,297 | 8.7639% | ₹103.42 | 52.24% |
| `Ref_LGBM_F0_F1_F2` | All archived rows | 836,297 | 8.7705% | ₹103.48 | 50.17% |
| `Ablation_F0_F1_F2_F3` | All archived rows | 836,297 | 8.7699% | ₹103.47 | 50.27% |
| `Ablation_F0_F1_F2_F6` | All archived rows | 836,297 | 8.7695% | ₹103.47 | 50.14% |
| `Ablation_All_Verified_F0_F6` | All archived rows | 836,297 | 8.7700% | ₹103.48 | 50.08% |
| `F8_direct_nominal` | All archived rows | 836,297 | 8.7556% | ₹103.71 | 51.51% |
| `F8_direct_log` | All archived rows | 836,297 | 8.7549% | ₹103.71 | 51.51% |
| `F8_CatBoost` | All archived rows | 836,297 | 8.7628% | ₹103.67 | 51.09% |
| `F8_Adaptive_3yr` | All archived rows | 836,297 | 8.8100% | ₹103.71 | 47.82% |
| `F8_Adaptive_5yr` | All archived rows | 836,297 | 8.7859% | ₹103.66 | 50.14% |
| `no_change` | India VIX ≥ 20 | 50,013 | 10.9604% | ₹132.78 | 0.13% |
| `hist_mean` | India VIX ≥ 20 | 50,013 | 10.2164% | ₹123.09 | 84.33% |
| `hist_median` | India VIX ≥ 20 | 50,013 | 10.9541% | ₹132.69 | 84.33% |
| `hier_shrinkage` | India VIX ≥ 20 | 50,013 | 10.9427% | ₹131.91 | 62.12% |
| `Ablation_F0` | India VIX ≥ 20 | 50,013 | 10.8853% | ₹130.57 | 54.88% |
| `Ablation_F0_F1` | India VIX ≥ 20 | 50,013 | 10.9057% | ₹131.38 | 67.16% |
| `Ref_LGBM_F0_F1_F2` | India VIX ≥ 20 | 50,013 | 10.9050% | ₹131.39 | 67.35% |
| `Ablation_F0_F1_F2_F3` | India VIX ≥ 20 | 50,013 | 10.8961% | ₹131.28 | 69.31% |
| `Ablation_F0_F1_F2_F6` | India VIX ≥ 20 | 50,013 | 10.9169% | ₹131.54 | 62.33% |
| `Ablation_All_Verified_F0_F6` | India VIX ≥ 20 | 50,013 | 10.9199% | ₹131.60 | 61.46% |
| `F8_direct_nominal` | India VIX ≥ 20 | 50,013 | 10.8859% | ₹130.60 | 52.67% |
| `F8_direct_log` | India VIX ≥ 20 | 50,013 | 10.8891% | ₹130.58 | 52.66% |
| `F8_CatBoost` | India VIX ≥ 20 | 50,013 | 10.8841% | ₹130.61 | 55.03% |
| `F8_Adaptive_3yr` | India VIX ≥ 20 | 50,013 | 10.7645% | ₹129.76 | 79.50% |
| `F8_Adaptive_5yr` | India VIX ≥ 20 | 50,013 | 10.7991% | ₹130.27 | 61.90% |

India VIX ≥ 20 contains 50,013 rows across 41 dates, with 84.33% positive returns. The high-VIX result for hierarchical shrinkage and that for LightGBM refer to separate saved forecasts.
A trading target date is available only where the local observed calendar covers the horizon. Displayed watchlist context is research-only. Attribution is unavailable unless separately supplied and verified.
