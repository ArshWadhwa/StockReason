# StockReason

## Current development release: v0.14.1-rc1

The normal local application serves six frozen prediction models across five analytical domains. Its latest verified release-candidate snapshot is dated **December 11, 2026**. The snapshot contains 7,387 saved engine predictions. Return Ranking has 1,120 eligible Full Universe scores and 345 eligible Liquid scores; both cohorts use the same fitted ranking model. These forecasts are **release-candidate results**, with prospective production qualification still pending. The older research and incumbent material below is historical context.

### Install and run

Use Python 3.12 and Node.js/npm. Private Hugging Face artifacts require `HF_TOKEN` in a local `.env` file or the environment. Never commit that token.

```bash
python3.12 setup.py
python3.12 verify.py
python3.12 start.py
```

The application starts at `http://127.0.0.1:4173/` and its API at `http://127.0.0.1:8000/`. If those ports are occupied, use `python3.12 start.py --api-port 18084 --ui-port 14177`. `setup.py` installs Python and frontend dependencies, builds the frontend, and verifies the pinned model and runtime data hashes. Model files and datasets are downloaded from the private Hugging Face repositories pinned in `config/distribution_manifest.json`.

### Release-candidate API

| Endpoint | Content |
| --- | --- |
| `/api/v2/engines` | Six engine definitions, units, model hashes and prospective status |
| `/api/v2/meta` | Snapshot identity, market date and ranking counts |
| `/api/v2/rankings?cohort=full` | 1,120 eligible rankings |
| `/api/v2/rankings?cohort=liquid` | 345 eligible liquid rankings from the same model scores |
| `/api/v2/risk-screener?cohort=full` | Saved six-engine scores for the frontend screener |
| `/api/v2/stocks/360ONE/predictions` | All six numerical predictions, units, availability and artifact hashes |
| `/api/v2/stocks/360ONE` | Candidate stock rank and dated context |
| `/api/v2/risk-forward` | Prospective qualification status; no fabricated outcomes |

Values are read from the verified December 11 snapshot. Unavailable predictions are `null` with an explicit status. Volatility values are daily fractions, liquidity and delivery values are probabilities, the downside floor is a fractional return, and Ranking is a cross-sectional score and ordinal rank. For example, `360ONE` has overall volatility `0.018786917319457537`, overnight volatility `0.006759948122003008`, liquidity probability `0.007804184811300305`, delivery probability `0.2090210640128501`, downside floor `-0.09425474678437025`, and ranking score `0.05617159276337058` in the saved snapshot. Historical v1 research endpoints remain separate.

Run `python3.12 -m pytest -q` for backend regression tests. The December 15 handover run completed with **140 passed, 4 skipped**; the frontend build passed through normal `setup.py`.

> **Multi-Horizon Quantitative Forecasting & Decision Support System for Indian Equity Markets**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/stockreason-models)

---

## 1. Project Overview

**StockReason** is an end-to-end machine-learning research repository and quantitative forecasting system designed for Indian equity markets (National Stock Exchange & Bombay Stock Exchange). Developed as an academic and empirical investigation into financial predictability, the platform rigorously examines whether gradient-boosted decision trees (LightGBM, CatBoost) and point-in-time fundamental features can outperform classical statistical baselines when predicting nominal equity prices over a 21-trading-day horizon (~1 calendar month).

---

## 2. Problem Statement

Forecasting future stock prices is notoriously challenging due to market efficiency, non-stationarity, extreme noise-to-signal ratios, and unadjusted corporate actions (splits, dividends, rights issues). Many academic projects report artificially inflated accuracy (e.g. `100 - MAPE`) or train models on unadjusted prices that leak future corporate events. StockReason addresses this by establishing:
- Strict corporate action quarantine rules.
- True future-price Mean Absolute Percentage Error (MAPE) and Rupee MAE.
- Zero-lookahead chronological data splitting with label realization purging ($t + H$).
- Direct empirical benchmarking against the No-Change Random Walk martingale baseline.

---

## 3. Project Objectives

1. **Absolute Nominal Price Forecasting:** Predict forward traded price $P_{t+21}$ via nominal return reconstruction: $\hat{P}_{t+21} = P_t \times (1.0 + \hat{R}_{t, 21})$.
2. **Financial Data Preprocessing:** Clean, deduplicate, and quarantine unadjusted corporate action discrepancies across 16 years of daily market trading.
3. **Feature Engineering:** Build point-in-time technical, market benchmark, cross-sectional, fundamental balance sheet, and institutional ownership features.
4. **Statistical & ML Model Comparison:** Systematically compare No-Change Random Walk, Historical Median, Hierarchical Shrinkage, LightGBM, and CatBoost models.
5. **Risk & Uncertainty Research:** Estimate recursive EWMA volatility, HAR-RV realized volatility, and split-conformal prediction intervals.
6. **Reproducible Academic Evaluation:** Deliver verified pipelines and pre-calculated reference fixtures for university evaluation and team collaboration.

---

## 4. Technology Stack

- **Core Runtime:** Python 3.10+ (Tested on Python 3.12.13 on Apple Silicon macOS and Linux x86_64).
- **Tabular & Machine Learning:** LightGBM 4.5+, CatBoost 1.2+, Scikit-Learn 1.3+, SciPy 1.14+.
- **High-Performance Data Processing:** PyArrow 12.0+, Pandas 2.0+, NumPy 1.24+.
- **Serving & Web Backend:** FastAPI 0.100+, Uvicorn 0.23+, Pydantic 2.0+.
- **Frontend Dashboard:** Vite 6+, React 19, TypeScript 6.
- **Model Distribution:** Hugging Face Hub Client (`huggingface_hub`).
- **Testing & Verification:** Pytest 8.0+.

---

## 5. System Architecture

```mermaid
flowchart TD
    subgraph Data Sources
        DS1[NSE Equities Bhavcopy<br>2010–2026] --> ING[01_ingestion.py]
        DS2[NIFTY 50 & INDIA VIX<br>Market Benchmarks] --> ING
        DS3[BSE XBRL Filings<br>Shareholding Patterns] --> ING
        DS4[Annual Balance Sheets<br>Point-in-Time Fundamentals] --> ING
    end

    subgraph Data Pipeline
        ING --> CLN[02_cleaning.py<br>Deduplication & CA Quarantine]
        CLN --> PRE[03_preprocessing.py<br>Quality & Collinearity Audit]
        PRE --> FEA[04_feature_engineering.py<br>68 Populated Features F0–F6]
        FEA --> SPL[05_data_splitting.py<br>Chronological 21D Purged Splits]
    end

    subgraph Modeling & Selection
        SPL --> TRN[06_training.py<br>Baselines, LightGBM, CatBoost]
        TRN --> EVL[07_evaluation.py<br>MAPE, Rupee MAE, Rank IC, Bootstrap]
    end

    subgraph Deployment & Application
        EVL --> MOD[models/ & HF Hub<br>Native Model Checkpoints]
        MOD --> INF[08_prediction.py<br>Inference Engine]
        INF --> API[api/main.py<br>FastAPI Backend]
        API --> UI[frontend/<br>React Decision UI]
    end
```

---

## 6. Dataset Description

The unified canonical dataset ([canonical_panel.parquet](file:///Users/aryan/Documents/AI%20Projects/StockReason/data/processed/canonical_panel.parquet)) comprises:
- **Total Observations:** $4,474,260$ daily records.
- **Universe:** $1,840$ actively traded Indian equities on the National Stock Exchange (NSE).
- **Historical Timespan:** January 4, 2010 to November 23, 2026 ($4,193$ trading sessions).
- **Format:** Columnar Apache Parquet (1.5 GB), verified SHA-256: `bd717815bd559aff58ed0ac9ef5ad69e4bf06dd3051c709d55036ac866305f24`.

### Feature Families
While $80$ features are registered in the schema ([feature_registry.json](file:///Users/aryan/Documents/AI%20Projects/StockReason/feature_registry.json)), exactly **68 features** are populated in the canonical panel:
- **F0 (Core Technicals, 17 features):** Multi-horizon returns (1d, 5d, 10d, 21d, 63d, 126d), realized volatility (20d, 60d), moving average distances (20d, 50d, 200d), RSI-14, MACD diff, high-low spread, turnover.
- **F1 (Market Benchmarks, 7 features):** NIFTY 50 returns, NIFTY volatility, India VIX level, 5-day VIX change, market breadth (% advancing).
- **F2 (Cross-Sectional Dynamics, 5 features):** Market-excess returns, cross-sectional volume/turnover/volatility percentiles.
- **F3 (Annual Fundamentals, 20 features):** Point-in-time revenue growth, margin expansion, net debt, interest coverage, free cash flow, P/E ratio, earnings yield.
- **F4 (Quarterly Financials, 9 features):** **0% populated** in pre-2024 canonical panel (local quarterly sample contains only $151$ symbols starting in 2019; excluded to prevent lookahead bias).
- **F5 (Corporate Announcements, 3 features):** **0% populated** in pre-2024 canonical panel (historical event feed starts strictly in 2024; excluded).
- **F6 (Ownership & Delivery, 19 features):** Promoter %, FII %, DII %, public %, delivery %, abnormal delivery ratio, Amihud illiquidity proxy.

---

## 7. Machine-Learning Methodology

1. **Chronological Splitting with Label Purging:**
   - **Development Partition (Train):** 2010-01-04 to 2022-12-31 ($3,294,937$ purged rows). Observations whose 21-day target realized on or after 2023-01-01 are purged.
   - **Calibration Partition (Val):** 2023-01-01 to 2023-12-31 ($257,941$ purged rows). Used for early stopping, shrinkage tuning, and conformal calibration.
   - **Diagnostic Holdout (Eval):** 2024-01-01 to 2026-11-23 ($836,297$ matched evaluation rows).
2. **Nominal-Price Reconstruction:** Models forecast return $\hat{R}_{t, 21}$. Predicted price is reconstructed as $\hat{P}_{t+21} = P_t \times (1.0 + \hat{R}_{t, 21})$.
3. **Statistical Baselines:**
   - *No-Change (Random Walk):* Martingale prior $\hat{R} = 0.0 \implies \hat{P}_{t+21} = P_t$.
   - *Hierarchical Shrinkage:* Stock median return shrunk toward market median ($\alpha=0.90$).
4. **Tree Regressors:**
   - *LightGBM:* 300 estimators, max depth 6, 31 leaves, L1 loss, subsample 0.8, colsample 0.8.
   - *CatBoost:* 300 iterations, depth 6, MAE loss.

---

## 8. Empirical Evaluation Results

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
3. **High volatility:** The archived table reports model-specific outcomes. The observed share of positive returns was 84.33% in the India VIX ≥ 20 slice.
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

## 9. Installation and frontend handover

Use the current release instructions at the top of this README. The former pipeline and manual frontend commands described an archived research workflow and are not the supported local startup for the six-engine release.

## 10. Repository Structure

```text
StockReason/
├── data/
│   ├── raw/                 # Raw market bhavcopies & index archives
│   ├── cleaned/             # Verified prices & reconciliation manifests
│   └── processed/           # Canonical panel (canonical_panel.parquet, 1.5GB)
│
├── pipeline/                # Numbered executable entry points
│   ├── 01_ingestion.py
│   ├── 02_cleaning.py
│   ├── 03_preprocessing.py
│   ├── 04_feature_engineering.py
│   ├── 05_data_splitting.py
│   ├── 06_training.py
│   ├── 07_evaluation.py
│   └── 08_prediction.py
│
├── src/                     # Reusable Python implementation packages
│   ├── preprocessing/       # Ingestion, cleaning, CA reconciliation, splitting
│   ├── features/            # Technical, market, fundamental, ownership features
│   ├── models/              # Baselines, LightGBM, CatBoost, residual learning
│   ├── evaluation/          # Metrics, comparison tables, bootstrap sensitivity
│   ├── inference/           # Predictor, model loader, forecast schema
│   ├── risk/                # EWMA volatility, HAR-RV, conformal intervals
│   └── utils/               # Calendar (NSE holidays), config, hash helpers
│
├── models/                  # Native serialized models & lineage manifests
│   ├── lightgbm_21d.txt     # Native LightGBM Booster text model
│   ├── catboost_21d.cbm     # Native CatBoost binary model
│   ├── manifest.json        # Detailed model lineage & checksum registry
│   └── config.json          # Framework versions & inference configuration
│
├── results/                 # Verified research evidence
│   ├── metrics/             # model_comparison.csv, feature_family_audit.csv
│   ├── predictions/         # predictions.parquet (836,297 rows × 104 columns)
│   └── figures/             # Distribution and timeline plots
│
├── scripts/                 # Operational CLI tools
│   ├── setup.py             # One-step workspace validation
│   ├── download_models.py   # Hugging Face download & checksum verify
│   └── upload_models.py     # Hugging Face staging & upload
│
├── api/                     # FastAPI backend
├── frontend/                # React / TypeScript dashboard
├── tests/                   # Pytest suite (regression & parity tests)
├── docs/                    # Architecture, methodology & results documentation
├── README.md                # Academic project documentation
├── requirements.txt         # Consolidated Python dependencies
├── pyproject.toml           # Project packaging metadata
├── .env.example             # Safe environment variable template
└── .gitignore               # Strict git exclusion rules
```

---

## 11. Hugging Face Model Distribution

Verified model artifacts are packaged for university team members:
- **Repository:** `stockreason-models` (Private/Team)
- **Pinned Revision:** `main` (Tag: `v0.14.0`)
- **Artifacts:**
  - `lightgbm/model.txt` (SHA-256: `6401867a2590147c84fe0e3fc288c461042e9a64ff86b7173aca8123ddd1b916`)
  - `catboost/model.cbm` (SHA-256: `af8493fe8d15c4a5bef0d005937b5199e57b71e815db984e9510fe31902e150d`)

### Teammate Workflow A: Model-Only Inference (No Large Dataset Required)
```python
from src.inference.model_loader import ModelLoader
from src.inference.predictor import StockReasonPredictor

# Load pre-trained models from models/ directory
predictor = StockReasonPredictor(model_type="lightgbm")
forecast = predictor.predict_single(symbol="RELIANCE", close=2500.0, horizon=21)
print(forecast.model_dump_json(indent=2))
```

### Teammate Workflow B: Full Research & Application Pipeline
The numbered scripts in `pipeline/` are diagnostics against existing artifacts. They check ingestion, cleaning, feature coverage, splits, model loading and archived metrics. They do not rebuild the canonical panel or reproduce the original model training. The original build and acquisition workflow and source provenance are unavailable in this checkout.

---

## 12. Limitations & Future Scope

1. **Market Efficiency & Nominal Price Martianism:** Tabular ML models cannot reliably beat the No-Change random walk on nominal rupee price error. Future research should prioritize cross-sectional long/short dollar-neutral ranking rather than directional price level prediction.
2. **Missing Historical Data Coverage:** Quarterly financial filings (F4) and corporate announcement feeds (F5) are unavailable pre-2024 for the vast majority of securities. Acquiring complete historical XBRL quarterly archives is necessary before testing quarterly fundamental surprise alpha.
3. **High volatility:** The archived table reports model-specific outcomes. The observed share of positive returns was 84.33% in the India VIX ≥ 20 slice.

---

## 13. References

1. Jegadeesh, N., & Titman, S. (1993). *Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency.* The Journal of Finance, 48(1), 65–91.
2. Gu, S., Kelly, B., & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning.* The Review of Financial Studies, 33(5), 2223–2273.
3. López de Prado, M. (2018). *Advances in Financial Machine Learning.* John Wiley & Sons.
4. National Stock Exchange of India (NSE). *Daily Bhavcopy & Settlement Deliveries Data (2010–2026).*
5. Bombay Stock Exchange (BSE). *XBRL Corporate Shareholding Pattern Filings (2015–2026).*

### Offline verification

With the local dataset, native artifact bundle, Python environment and frontend dependencies already provisioned, run `sh scripts/check_offline.sh`. `requirements.lock` records the working Python 3.12 macOS package set. The offline workflow expects a self-hosted checkout provisioned at the requested revision with local evidence and installed packages. It does not download dependencies or data.
