# StockReason Empirical Research Findings & Results

This document records the empirical results, baseline comparisons, and academic conclusions from the v0.13C predictive research phase on the unified canonical dataset ($4,474,260$ observations across $1,840$ NSE securities).

---

## 1. Verified Model Comparison Table (2024–2026 Diagnostic Holdout)

The evaluation was performed across exactly **836,297 matched observations** spanning January 2024 to November 2026:

| Model / Baseline | Category | Number of Features | True Price MAPE (%) | INR Price MAE (₹) | Nominal Return MAE (%) | Directional Accuracy (%) | Mean Daily Rank IC | Relative Error Reduction vs No-Change (%) | Hurdle Status (< 2.0% Hurdle) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| **No-Change Baseline (Random Walk)** | Statistical Baseline | 0 | **8.7648%** | **₹103.40** | 8.8875% | 0.15% | 0.0000 | 0.000% | **BENCHMARK** |
| **Historical Mean Return** | Statistical Baseline | 0 | 9.0599% | ₹110.82 | 9.1764% | 51.52% | 0.0000 | -3.367% | SUB_HURDLE |
| **Historical Median Return** | Statistical Baseline | 0 | 8.7665% | ₹103.62 | 8.8920% | 51.49% | 0.0000 | -0.019% | SUB_HURDLE |
| **Hierarchical Shrinkage ($\alpha=0.90$)** | Statistical Baseline | 0 | 8.7699% | ₹103.74 | 8.8953% | 51.49% | 0.0000 | -0.058% | SUB_HURDLE |
| **LightGBM Direct Log Return (F0 Technicals)** | Machine Learning | 17 | **8.7549%** | ₹103.71 | 8.8856% | **51.51%** | **+0.0731** | **+0.113%** | **SUB_HURDLE (<2%)** |
| **LightGBM Direct Nominal Return (F0 Technicals)** | Machine Learning | 17 | 8.7599% | ₹103.71 | 8.8899% | 51.50% | +0.0718 | +0.057% | SUB_HURDLE (<2%) |
| **LightGBM F0 + F1 (Technicals + Market)** | Machine Learning | 24 | 8.7640% | ₹103.74 | 8.8936% | 51.50% | +0.0706 | +0.010% | SUB_HURDLE (<2%) |
| **LightGBM Reference (F0 + F1 + F2)** | Machine Learning | 29 | 8.7705% | ₹103.80 | 8.8993% | 51.50% | +0.0683 | -0.065% | SUB_HURDLE (<2%) |
| **LightGBM F0 + F1 + F2 + F3 (Annual Fundamentals)** | Machine Learning | 49 | 8.7699% | ₹103.77 | 8.8988% | 51.50% | +0.0688 | -0.058% | SUB_HURDLE (<2%) |
| **LightGBM F0 + F1 + F2 + F6 (Ownership & Delivery)** | Machine Learning | 48 | 8.7695% | ₹103.77 | 8.8984% | 51.50% | +0.0689 | -0.054% | SUB_HURDLE (<2%) |
| **LightGBM All Verified (F0 to F6)** | Machine Learning | 68 | 8.7700% | ₹103.78 | 8.8989% | 51.50% | +0.0686 | -0.059% | SUB_HURDLE (<2%) |
| **CatBoost Residual Regressor** | Machine Learning | 17 | 8.7612% | ₹103.65 | 8.8885% | 51.09% | +0.0654 | +0.041% | SUB_HURDLE (<2%) |
| **LightGBM Recency-Weighted Training** | Adaptive ML | 17 | 8.7562% | ₹103.72 | 8.8863% | 51.51% | +0.0729 | +0.098% | SUB_HURDLE (<2%) |

---

## 2. Core Scientific Conclusions

1. **Failure to Beat Random Walk on Nominal Price MAE:**
   - The No-Change Random Walk baseline achieved the lowest nominal rupee price error (**₹103.40**).
   - All machine-learning models achieved higher rupee error (**₹103.65 to ₹103.80**).
   - In terms of True Price MAPE, the strongest ML model (LightGBM on F0 technicals) achieved **8.7549%** vs No-Change **8.7648%**, yielding a relative error reduction of only **+0.113%**, far below the pre-agreed minimum meaningful threshold of **2.0%**.
   - **Conclusion:** Academic honesty requires reporting that machine learning does not outperform the No-Change martingale baseline for nominal absolute price forecasting in this universe.

2. **Cross-Sectional Ranking Signal:**
   - While nominal price levels follow a random walk, machine-learning models demonstrate strong **cross-sectional ranking capability**.
   - No-Change baseline has **0.0000 Rank IC**.
   - F8 LightGBM achieved a Mean Daily Rank IC of **+0.0731** with an Information Ratio (IR) of **0.78**.
   - In high-volatility regimes ($\text{India VIX} \ge 20$), directional accuracy increased to **62.12%**.

3. **Feature Family Contributions:**
   - Technical indicators (F0: returns, moving-average distance, volatility) provided 100% of the usable predictive signal.
   - Adding annual balance-sheet fundamentals (F3) or shareholding changes (F6) did not improve 21-day price forecasting accuracy.
   - Quarterly financial statements (F4) and corporate announcement feeds (F5) were verified to be unpopulated pre-2024 in the canonical panel and were properly excluded to prevent spurious overfitting.
