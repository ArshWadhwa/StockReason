#!/usr/bin/env python3
"""Reproducible developer-only refit entry point for the six approved StockReason recipes.

NOT invoked during installation (setup.py), startup (start.py), or daily refresh (refresh.py).
Produces a new immutable pre-1.0 release under models/releases/<release_version>/.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.evaluation.ranking_experiment import PARAMS as RANK_PARAMS, prepare as prepare_ranking, set_targets as set_ranking_targets, thin
from src.evaluation.walk_forward import HORIZON, TARGET
from src.inference.daily_pipeline import DELIVERY_THRESHOLD_PCT, LIQUIDITY_THRESHOLD, build_six_engine_features
from src.inference.six_engine_registry import APPROVED_ENGINE_IDS, SixEngineRegistry
from src.modules.common.data_loader import Panel, forward
from src.modules.common.market import returns as aligned_returns
from src.modules.common.model import PARAMS as BASE_LGB_PARAMS
from src.modules.delivery_churn import targets as deliv_targets
from src.modules.downside_conformal_var import evaluate as var_eval
from src.modules.liquidity_regime import targets as liq_targets

APPROVED_RECIPES = (
    "p04_yz_own_17f",
    "overnight_lgbm_huber_duan",
    "p04_challenger_15f",
    "deliv_enh_hpo_raw",
    "loc_scale_stat_lgbm",
    "p04_t1_58f",
)

DEFAULT_PANEL = ROOT / "data/processed/canonical_panel_corrected_20261211.parquet"
DEFAULT_NIFTY = ROOT / "data/external/sector_indices/NIFTY_50_corrected_20261211.parquet"
V014_MANIFEST = ROOT / "models/releases/v0.14.0-rc1/release_manifest.json"
LGB_JOBS = 6


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_adjusted_ohlc(root: Path, max_date: pd.Timestamp) -> pd.DataFrame:
    price_dir = root / "data/indian-markets/prices_adjusted"
    files = sorted(price_dir.glob("nse_*.parquet"))
    # Prefer accepted 2026 partition if it extends further than data/indian-markets/prices_adjusted/nse_2026.parquet
    acc_2026 = root / "data/refresh/accepted/20261212T141208Z-7c99a61c/sources/prices_adjusted/nse_2026.parquet"
    parts = []
    for f in files:
        src = acc_2026 if (f.name == "nse_2026.parquet" and acc_2026.is_file()) else f
        parts.append(
            pd.read_parquet(
                src,
                columns=["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "adj_factor_cumulative", "adj_close"],
            )
        )
    ohlc = pd.concat(parts, ignore_index=True)
    ohlc = ohlc[ohlc["series"] == "EQ"].drop(columns=["series"])
    ohlc["date"] = pd.to_datetime(ohlc["date"])
    ohlc = ohlc[ohlc["date"] <= max_date].drop_duplicates(subset=["date", "symbol"], keep="last")
    fac = ohlc["adj_factor_cumulative"].fillna(1.0).to_numpy(dtype=np.float32)
    ohlc["adj_open"] = (ohlc["open"].to_numpy(dtype=np.float32) * fac).astype(np.float32)
    ohlc["adj_high"] = (ohlc["high"].to_numpy(dtype=np.float32) * fac).astype(np.float32)
    ohlc["adj_low"] = (ohlc["low"].to_numpy(dtype=np.float32) * fac).astype(np.float32)
    ohlc["adj_prev_close"] = (ohlc["prev_close"].to_numpy(dtype=np.float32) * fac).astype(np.float32)
    return ohlc


def _forward(values: np.ndarray, days: int, stat: str = "mean", min_periods: int = 15) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=np.float32)
    rolled = getattr(pd.DataFrame(values).rolling(days, min_periods=min_periods), stat)().to_numpy(dtype=np.float32)
    result[:-days] = rolled[days:]
    return result


def _forward_yz_target(panel: Panel) -> np.ndarray:
    op = panel.matrix("adj_open")
    hi = panel.matrix("adj_high")
    lo = panel.matrix("adj_low")
    cl = panel.matrix("adj_close")
    pr = panel.matrix("adj_prev_close")
    valid = (
        np.isfinite(op) & np.isfinite(hi) & np.isfinite(lo)
        & np.isfinite(cl) & np.isfinite(pr)
        & (op > 0) & (lo > 0) & (cl > 0) & (pr > 0)
        & (hi >= np.maximum(op, cl)) & (lo <= np.minimum(op, cl))
    )
    over = np.where(valid, np.log(np.maximum(op, 1e-6) / np.maximum(pr, 1e-6)), np.nan)
    intra = np.where(valid, np.log(np.maximum(cl, 1e-6) / np.maximum(op, 1e-6)), np.nan)
    rs = np.where(
        valid,
        np.log(np.maximum(hi, 1e-6) / np.maximum(op, 1e-6)) * np.log(np.maximum(hi, 1e-6) / np.maximum(cl, 1e-6))
        + np.log(np.maximum(lo, 1e-6) / np.maximum(op, 1e-6)) * np.log(np.maximum(lo, 1e-6) / np.maximum(cl, 1e-6)),
        np.nan,
    )
    var_o = _forward(over, HORIZON, "var", min_periods=15)
    var_c = _forward(intra, HORIZON, "var", min_periods=15)
    mean_rs = _forward(rs, HORIZON, "mean", min_periods=15)
    k = 0.34 / (1.34 + (HORIZON + 1.0) / max(HORIZON - 1.0, 1.0))
    yz = np.sqrt(np.maximum(var_o + k * var_c + (1.0 - k) * mean_rs, 0.0))
    return panel.vector(yz).astype(np.float64)


def _verify_reload(model: Any, path: Path, x_sample: pd.DataFrame, is_clf: bool) -> float:
    booster = lgb.Booster(model_file=str(path))
    p_orig = model.predict_proba(x_sample)[:, 1] if is_clf else model.predict(x_sample)
    p_rel = booster.predict(x_sample.to_numpy(dtype=np.float32))
    diff = float(np.max(np.abs(p_orig - p_rel)))
    if diff > 1e-6 or not np.isfinite(p_rel).all():
        raise RuntimeError(f"Reload verification failed for {path.name}: max_abs_diff={diff}")
    return diff


def run_refit(cutoff: str, release_version: str, panel_path: Path, nifty_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not release_version.startswith("v0."):
        raise ValueError("Pre-1.0 policy requires release version starting with v0.")
    out_dir = ROOT / "models/releases" / release_version
    if out_dir.exists():
        raise FileExistsError(f"Immutable release directory already exists: {out_dir}")

    base_manifest = json.loads(V014_MANIFEST.read_text())
    panel_sha = _sha256_file(panel_path)
    nifty_sha = _sha256_file(nifty_path)

    # Load canonical panel columns needed for engines 1-5
    req_cols = sorted({
        "date", "symbol", "series", "close", "prev_close", "volume", "turnover",
        "ret_1d", "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d",
        "vol_20d", "vol_60d", "dist_ma20", "dist_ma50", "dist_ma200", "rsi_14",
        "macd_diff", "hl_spread", "vol_ratio_20d", "log_turnover",
        "nifty50_ret_1d", "nifty50_ret_5d", "nifty50_ret_21d", "nifty50_vol_20d",
        "india_vix_level", "india_vix_change_5d", "excess_ret_market_1d",
        "excess_ret_market_21d", "market_breadth_pct_up", "cross_sec_volume_pctile",
        "cross_sec_turnover_pctile", "cross_sec_vol_pctile",
        "delivery_pct", "abnormal_delivery_ratio", "delivery_pct_spread",
        "turnover_20d_ma", "turnover_ratio_20d", "amihud_illiquidity",
        "target_return_21d", "is_nominal_target_valid_21d",
    })
    df = pd.read_parquet(panel_path, columns=req_cols)
    df["date"] = pd.to_datetime(df["date"])
    max_date = df["date"].max()
    sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
    cutoff_ts = pd.Timestamp(cutoff)
    if cutoff_ts not in sessions:
        raise ValueError(f"Cutoff {cutoff} is not a valid session in {panel_path.name}")
    cutoff_idx = int(sessions.searchsorted(cutoff_ts))
    if cutoff_idx + HORIZON >= len(sessions):
        raise ValueError(f"Cutoff {cutoff} does not have {HORIZON} matured forward sessions (max={max_date.date()})")
    realized_end = sessions[cutoff_idx + HORIZON]

    ohlc = _load_adjusted_ohlc(ROOT, max_date)
    df = df.merge(
        ohlc[["date", "symbol", "adj_open", "adj_high", "adj_low", "adj_close", "adj_prev_close"]],
        on=["date", "symbol"],
        how="left",
    )
    panel = Panel(df)
    feat_df = build_six_engine_features(panel)
    p_full = Panel(feat_df)
    raw = p_full.raw

    old_cutoff_ts = pd.Timestamp("2026-10-23")
    is_le_cutoff = (raw["date"] <= cutoff_ts).to_numpy()
    is_new_window = ((raw["date"] > old_cutoff_ts) & (raw["date"] <= cutoff_ts)).to_numpy()
    stride5 = (p_full.day % 5 == 0)

    out_dir.mkdir(parents=True, exist_ok=False)
    artifacts_meta: Dict[str, Any] = {}
    new_engines: Dict[str, Any] = {}

    # 1. Overall Volatility (p04_yz_own_17f)
    e1 = "overall_volatility_v1"
    f1 = base_manifest["engines"][e1]["features"]
    y_yz = _forward_yz_target(p_full)
    y_log_yz = np.log(np.maximum(y_yz, 1e-5))
    v1 = np.isfinite(y_yz) & np.isfinite(feat_df[f1].to_numpy()).all(axis=1)
    fit1 = is_le_cutoff & v1 & stride5
    t_s = time.perf_counter()
    m1 = LGBMRegressor(**{**BASE_LGB_PARAMS, "n_jobs": LGB_JOBS, "n_estimators": 250, "learning_rate": 0.05}, objective="huber").fit(feat_df.loc[fit1, f1], y_log_yz[fit1])
    p1 = out_dir / "overall_volatility.txt"
    m1.booster_.save_model(str(p1))
    d1 = _verify_reload(m1, p1, feat_df.loc[fit1, f1].head(50), is_clf=False)
    artifacts_meta[e1] = {
        "train_rows": int(fit1.sum()),
        "eligible_rows_le_cutoff": int((is_le_cutoff & v1).sum()),
        "additional_matured_rows": int((is_new_window & v1).sum()),
        "duration_sec": round(time.perf_counter() - t_s, 2),
        "reload_max_abs_diff": d1,
    }
    new_engines[e1] = {**base_manifest["engines"][e1], "artifact": p1.name, "sha256": _sha256_file(p1), "model_version": release_version.lstrip("v"), "training_cutoff": cutoff, "realized_label_end": str(realized_end.date()), "training_rows": int(fit1.sum())}

    # 2. Overnight Volatility (overnight_lgbm_huber_duan)
    e2 = "overnight_volatility_v1"
    f2 = base_manifest["engines"][e2]["features"]
    g_mat = p_full.matrix("overnight_g")
    y_on = p_full.vector(np.sqrt(_forward(g_mat ** 2, HORIZON, "mean", min_periods=15))).astype(np.float64)
    y_log_on = np.log(np.maximum(y_on, 1e-5))
    x_on = feat_df[f2].copy()
    v2 = np.isfinite(y_on) & np.isfinite(x_on.to_numpy()).all(axis=1)
    cal_cut = sessions[max(0, cutoff_idx - 126)]
    m_on_full = is_le_cutoff & v2
    fit2 = m_on_full & (raw["date"] <= cal_cut).to_numpy() & stride5
    cal2 = m_on_full & (raw["date"] > cal_cut).to_numpy()
    t_s = time.perf_counter()
    m2 = LGBMRegressor(**{**BASE_LGB_PARAMS, "n_jobs": LGB_JOBS, "n_estimators": 200, "learning_rate": 0.05}, objective="huber").fit(x_on.loc[fit2], y_log_on[fit2])
    smear_on = float(np.mean(np.exp(y_log_on[cal2] - m2.predict(x_on.loc[cal2]))))
    p2 = out_dir / "overnight_volatility.txt"
    m2.booster_.save_model(str(p2))
    d2 = _verify_reload(m2, p2, x_on.loc[fit2].head(50), is_clf=False)
    artifacts_meta[e2] = {
        "train_rows": int(fit2.sum()),
        "calibration_rows": int(cal2.sum()),
        "calibration_start": str(cal_cut.date()),
        "eligible_rows_le_cutoff": int(m_on_full.sum()),
        "additional_matured_rows": int((is_new_window & v2).sum()),
        "duan_smear_factor": smear_on,
        "duration_sec": round(time.perf_counter() - t_s, 2),
        "reload_max_abs_diff": d2,
    }
    new_engines[e2] = {**base_manifest["engines"][e2], "artifact": p2.name, "sha256": _sha256_file(p2), "model_version": release_version.lstrip("v"), "training_cutoff": cutoff, "realized_label_end": str(realized_end.date()), "training_rows": int(fit2.sum()), "calibration": {"duan_smear_factor": smear_on, "calibration_window_sessions": 126, "calibration_cutoff": cutoff}}

    # 3. Liquidity Risk (p04_challenger_15f)
    e3 = "liquidity_risk_v1"
    f3 = base_manifest["engines"][e3]["features"]
    y_liq_cont, lcur = liq_targets.targets(p_full)
    y_liq_bin = (y_liq_cont >= LIQUIDITY_THRESHOLD).astype(int)
    v3 = np.isfinite(y_liq_cont) & np.isfinite(lcur) & np.isfinite(feat_df[f3].to_numpy()).all(axis=1)
    fit3 = is_le_cutoff & v3 & stride5
    t_s = time.perf_counter()
    m3 = LGBMClassifier(**{**BASE_LGB_PARAMS, "n_jobs": LGB_JOBS}, objective="binary").fit(feat_df.loc[fit3, f3], y_liq_bin[fit3])
    p3 = out_dir / "liquidity_risk.txt"
    m3.booster_.save_model(str(p3))
    d3 = _verify_reload(m3, p3, feat_df.loc[fit3, f3].head(50), is_clf=True)
    artifacts_meta[e3] = {
        "train_rows": int(fit3.sum()),
        "eligible_rows_le_cutoff": int((is_le_cutoff & v3).sum()),
        "additional_matured_rows": int((is_new_window & v3).sum()),
        "duration_sec": round(time.perf_counter() - t_s, 2),
        "reload_max_abs_diff": d3,
    }
    new_engines[e3] = {**base_manifest["engines"][e3], "artifact": p3.name, "sha256": _sha256_file(p3), "model_version": release_version.lstrip("v"), "training_cutoff": cutoff, "realized_label_end": str(realized_end.date()), "training_rows": int(fit3.sum())}

    # 4. Settlement Delivery (deliv_enh_hpo_raw)
    e4 = "settlement_delivery_v1"
    f4 = base_manifest["engines"][e4]["features"]
    ydl_cont, dcur = deliv_targets.targets(p_full)
    ydl_bin = (ydl_cont.astype(np.float64) >= DELIVERY_THRESHOLD_PCT).astype(int)
    v4 = np.isfinite(ydl_cont) & np.isfinite(dcur) & np.isfinite(feat_df[f4].to_numpy()).all(axis=1)
    fit4 = is_le_cutoff & v4 & stride5
    hpo_del_prm = {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 150, "reg_alpha": 1.0, "reg_lambda": 2.0}
    t_s = time.perf_counter()
    m4 = LGBMClassifier(**{**BASE_LGB_PARAMS, "n_jobs": LGB_JOBS, **hpo_del_prm}, objective="binary").fit(feat_df.loc[fit4, f4], ydl_bin[fit4])
    p4 = out_dir / "settlement_delivery.txt"
    m4.booster_.save_model(str(p4))
    d4 = _verify_reload(m4, p4, feat_df.loc[fit4, f4].head(50), is_clf=True)
    artifacts_meta[e4] = {
        "train_rows": int(fit4.sum()),
        "eligible_rows_le_cutoff": int((is_le_cutoff & v4).sum()),
        "additional_matured_rows": int((is_new_window & v4).sum()),
        "duration_sec": round(time.perf_counter() - t_s, 2),
        "reload_max_abs_diff": d4,
    }
    new_engines[e4] = {**base_manifest["engines"][e4], "artifact": p4.name, "sha256": _sha256_file(p4), "model_version": release_version.lstrip("v"), "training_cutoff": cutoff, "realized_label_end": str(realized_end.date()), "training_rows": int(fit4.sum())}

    # 5. Downside Floor (loc_scale_stat_lgbm)
    e5 = "downside_floor_v1"
    f5 = base_manifest["engines"][e5]["features"]
    yd = var_eval.targets(p_full).astype(np.float64)
    scale_21d = np.maximum(feat_df["rv20"].to_numpy(dtype=np.float64) * np.sqrt(21.0), 0.015)
    z_stat = yd / scale_21d
    v5 = np.isfinite(yd) & np.isfinite(scale_21d) & np.isfinite(feat_df[f5].to_numpy()).all(axis=1)
    fit5 = is_le_cutoff & v5 & stride5
    p05_prm = {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 250, "reg_alpha": 3.0, "reg_lambda": 8.0, "colsample_bytree": 1.0}
    t_s = time.perf_counter()
    m5 = LGBMRegressor(**{**BASE_LGB_PARAMS, "n_jobs": LGB_JOBS, **p05_prm}, objective="quantile", alpha=0.10).fit(feat_df.loc[fit5, f5], z_stat[fit5])
    p5 = out_dir / "downside_floor.txt"
    m5.booster_.save_model(str(p5))
    d5 = _verify_reload(m5, p5, feat_df.loc[fit5, f5].head(50), is_clf=False)
    artifacts_meta[e5] = {
        "train_rows": int(fit5.sum()),
        "eligible_rows_le_cutoff": int((is_le_cutoff & v5).sum()),
        "additional_matured_rows": int((is_new_window & v5).sum()),
        "duration_sec": round(time.perf_counter() - t_s, 2),
        "reload_max_abs_diff": d5,
    }
    new_engines[e5] = {**base_manifest["engines"][e5], "artifact": p5.name, "sha256": _sha256_file(p5), "model_version": release_version.lstrip("v"), "training_cutoff": cutoff, "realized_label_end": str(realized_end.date()), "training_rows": int(fit5.sum())}

    # 6. Return Ranking (p04_t1_58f)
    e6 = "return_ranking_v1"
    f6 = base_manifest["engines"][e6]["features"]
    # Free large intermediate frames before ranking prepare
    del df, feat_df, p_full, panel
    df_rk, dates_rk, clean_rk, extra_rk = prepare_ranking(ROOT, annual_filings=None, panel_path=panel_path, nifty_path=nifty_path)
    df_rk = set_ranking_targets(df_rk)
    # Verify exact 58 feature schema
    if list(clean_rk) + list(extra_rk) != f6:
        raise RuntimeError("Ranking 58-feature schema mismatch against release manifest")
    tr_fin = thin(df_rk[df_rk["date"] <= cutoff_ts], dates_rk[::10], "rank_target").sort_values(["date", "symbol"])
    v6_all = df_rk["rank_target"].notna() & np.isfinite(df_rk[f6].to_numpy()).all(axis=1)
    t_s = time.perf_counter()
    m6 = LGBMRegressor(**{**RANK_PARAMS, "n_jobs": LGB_JOBS}, objective="regression", n_estimators=300).fit(tr_fin[f6], tr_fin["rank_target"])
    p6 = out_dir / "return_ranking.txt"
    m6.booster_.save_model(str(p6))
    d6 = _verify_reload(m6, p6, tr_fin[f6].head(50), is_clf=False)
    artifacts_meta[e6] = {
        "train_rows": int(len(tr_fin)),
        "eligible_rows_le_cutoff": int(((df_rk["date"] <= cutoff_ts) & v6_all).sum()),
        "additional_matured_rows": int(((df_rk["date"] > old_cutoff_ts) & (df_rk["date"] <= cutoff_ts) & v6_all).sum()),
        "duration_sec": round(time.perf_counter() - t_s, 2),
        "reload_max_abs_diff": d6,
    }
    new_engines[e6] = {**base_manifest["engines"][e6], "artifact": p6.name, "sha256": _sha256_file(p6), "model_version": release_version.lstrip("v"), "training_cutoff": cutoff, "realized_label_end": str(realized_end.date()), "training_rows": int(len(tr_fin))}

    new_manifest = {
        "release_version": release_version,
        "status": "INTEGRATED_VERIFIED_RELEASE_CANDIDATE_PROSPECTIVE_PENDING",
        "prospective_windows_matured": 0,
        "prospective_windows_required": 6,
        "dataset_sha256": panel_sha,
        "nifty_benchmark_sha256": nifty_sha,
        "strict_allowlist": list(APPROVED_ENGINE_IDS),
        "domains": base_manifest["domains"],
        "engines": new_engines,
        "runtime_policy": base_manifest.get("runtime_policy", {}),
        "weights_frozen": True,
        "latest_market_data_date": str(max_date.date()),
        "training_cutoff": cutoff,
        "realized_label_end": str(realized_end.date()),
        "software_versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    manifest_path = out_dir / "release_manifest.json"
    manifest_path.write_text(json.dumps(new_manifest, indent=2) + "\n")

    # Strict reload & contract verification via SixEngineRegistry
    reg = SixEngineRegistry(out_dir)
    reg.load_all()

    evidence = {
        "release_version": release_version,
        "training_cutoff": cutoff,
        "realized_label_end": str(realized_end.date()),
        "latest_market_data_date": str(max_date.date()),
        "panel_path": str(panel_path.relative_to(ROOT)),
        "panel_sha256": panel_sha,
        "nifty_path": str(nifty_path.relative_to(ROOT)),
        "nifty_sha256": nifty_sha,
        "loaded_model_identities": reg.loaded_model_identities,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "engines": artifacts_meta,
    }
    (out_dir / "training_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", required=True, help="Maximum eligible formation date (YYYY-MM-DD).")
    parser.add_argument("--release-version", required=True, help="New immutable pre-1.0 release identifier (e.g. v0.14.1-rc1).")
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL, help="Path to corrected canonical panel parquet.")
    parser.add_argument("--nifty", type=Path, default=DEFAULT_NIFTY, help="Path to corrected NIFTY 50 parquet.")
    parser.add_argument("--dry-run", action="store_true", help="Print exact refit configuration without fitting.")
    args = parser.parse_args()

    if not args.release_version.startswith("v0."):
        print("FAIL: Pre-1.0 policy requires release version starting with v0.", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"DRY RUN: Would refit {APPROVED_RECIPES} up to cutoff={args.cutoff} from {args.panel} into models/releases/{args.release_version}/")
        return 0
    evidence = run_refit(args.cutoff, args.release_version, args.panel, args.nifty)
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
