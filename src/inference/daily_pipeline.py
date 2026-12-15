"""Single coordinated daily inference pipeline for the six approved StockReason engines."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.inference.six_engine_registry import APPROVED_ENGINE_IDS, RegistryError, SixEngineRegistry
from src.modules.common.data_loader import Panel
from src.modules.common.market import returns as aligned_returns
from src.modules.delivery_churn import features as deliv_features, targets as deliv_targets
from src.modules.liquidity_regime import features as liq_features, targets as liq_targets

DELIVERY_THRESHOLD_PCT = 55.224761962890625
LIQUIDITY_THRESHOLD = 1.8176705837249756


def _trailing(values: np.ndarray, days: int, stat: str = "mean", min_periods: Optional[int] = None) -> np.ndarray:
    mp = days if min_periods is None else min_periods
    window = pd.DataFrame(values).rolling(days, min_periods=mp)
    return getattr(window, stat)().to_numpy(dtype=np.float32)


def _yang_zhang_components(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    prev_cl: np.ndarray,
    window: int,
    min_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal Yang-Zhang volatility components on (T, N) matrices."""
    valid = (
        np.isfinite(op) & np.isfinite(hi) & np.isfinite(lo)
        & np.isfinite(cl) & np.isfinite(prev_cl)
        & (op > 0) & (lo > 0) & (cl > 0) & (prev_cl > 0)
        & (hi >= np.maximum(op, cl)) & (lo <= np.minimum(op, cl))
    )
    over = np.where(valid, np.log(np.maximum(op, 1e-6) / np.maximum(prev_cl, 1e-6)), np.nan)
    intra = np.where(valid, np.log(np.maximum(cl, 1e-6) / np.maximum(op, 1e-6)), np.nan)
    rs = np.where(
        valid,
        np.log(np.maximum(hi, 1e-6) / np.maximum(op, 1e-6)) * np.log(np.maximum(hi, 1e-6) / np.maximum(cl, 1e-6))
        + np.log(np.maximum(lo, 1e-6) / np.maximum(op, 1e-6)) * np.log(np.maximum(lo, 1e-6) / np.maximum(cl, 1e-6)),
        np.nan,
    )
    var_o = _trailing(over, window, "var", min_periods=min_periods)
    var_c = _trailing(intra, window, "var", min_periods=min_periods)
    mean_rs = _trailing(rs, window, "mean", min_periods=min_periods)
    k = 0.34 / (1.34 + (window + 1.0) / max(window - 1.0, 1.0))
    yz = np.sqrt(np.maximum(var_o + k * var_c + (1.0 - k) * mean_rs, 0.0))
    vol_o = np.sqrt(np.maximum(var_o, 0.0))
    vol_c = np.sqrt(np.maximum(var_c, 0.0))
    vol_rs = np.sqrt(np.maximum(mean_rs, 0.0))
    return yz, vol_o, vol_c, vol_rs


def build_six_engine_features(panel: Panel, ohlc_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute the exact union feature matrix required by the six approved engines."""
    raw = panel.raw.copy()
    if ohlc_df is not None and not all(
        c in raw.columns for c in ("adj_open", "adj_high", "adj_low", "adj_close", "adj_prev_close")
    ):
        merge_cols = [c for c in ("date", "symbol", "adj_open", "adj_high", "adj_low", "adj_close", "adj_prev_close") if c in ohlc_df.columns]
        raw = raw.merge(ohlc_df[merge_cols], on=["date", "symbol"], how="left")
        panel = Panel(raw)

    # 1. Trailing close-to-close RMS volatility (daily units)
    ret_mat = aligned_returns(panel)
    rv20 = panel.vector(np.sqrt(_trailing(ret_mat ** 2, 20, "mean", min_periods=12)))
    rv60 = panel.vector(np.sqrt(_trailing(ret_mat ** 2, 60, "mean", min_periods=30)))

    # 2. Overnight features (using exact adjusted overnight return log(adj_open / adj_prev_close))
    adj_open = raw["adj_open"].to_numpy(dtype=np.float64)
    adj_prev = raw["adj_prev_close"].to_numpy(dtype=np.float64)
    adj_high = np.maximum(raw["adj_high"].to_numpy(dtype=np.float64), 1e-6)
    adj_low = np.maximum(raw["adj_low"].to_numpy(dtype=np.float64), 1e-6)
    adj_close = np.maximum(raw["adj_close"].to_numpy(dtype=np.float64), 1e-6)

    ok_px = np.isfinite(adj_open) & np.isfinite(adj_prev) & (adj_open > 0) & (adj_prev > 0)
    g = np.full(len(raw), np.nan, dtype=np.float64)
    g[ok_px] = np.clip(np.log(adj_open[ok_px] / adj_prev[ok_px]), -0.50, 0.50)
    raw["overnight_g"] = g.astype(np.float32)

    p_full = Panel(raw)
    g_mat = p_full.matrix("overnight_g")
    g_neg = np.minimum(g_mat, 0.0)
    on_5 = p_full.vector(np.sqrt(_trailing(g_mat ** 2, 5, "mean", min_periods=3)))
    on_21 = p_full.vector(np.sqrt(_trailing(g_mat ** 2, 21, "mean", min_periods=12)))
    on_60 = p_full.vector(np.sqrt(_trailing(g_mat ** 2, 60, "mean", min_periods=30)))
    on_down_21 = p_full.vector(np.sqrt(_trailing(g_neg ** 2, 21, "mean", min_periods=12)))
    on_down_60 = p_full.vector(np.sqrt(_trailing(g_neg ** 2, 60, "mean", min_periods=30)))
    gap_neg1pct_cnt5 = p_full.vector(_trailing((g_mat < -0.01).astype(np.float32), 5, "sum", min_periods=3))
    close_loc = np.clip((adj_close - adj_low) / np.maximum(adj_high - adj_low, 1e-6), 0.0, 1.0)
    vol20_daily = raw["vol_20d"].to_numpy(dtype=np.float64) / np.sqrt(252.0)

    # 3. Yang-Zhang causal features (5, 21, 63)
    op_m = p_full.matrix("adj_open")
    hi_m = p_full.matrix("adj_high")
    lo_m = p_full.matrix("adj_low")
    cl_m = p_full.matrix("adj_close")
    pr_m = p_full.matrix("adj_prev_close")
    yz_5_m, _, _, _ = _yang_zhang_components(op_m, hi_m, lo_m, cl_m, pr_m, 5, 3)
    yz_21_m, vol_o_21_m, vol_c_21_m, vol_rs_21_m = _yang_zhang_components(op_m, hi_m, lo_m, cl_m, pr_m, 21, 12)
    yz_63_m, _, _, _ = _yang_zhang_components(op_m, hi_m, lo_m, cl_m, pr_m, 63, 35)

    yz_5 = p_full.vector(yz_5_m)
    yz_21 = p_full.vector(yz_21_m)
    yz_63 = p_full.vector(yz_63_m)
    vol_o_21 = p_full.vector(vol_o_21_m)
    vol_c_21 = p_full.vector(vol_c_21_m)
    vol_rs_21 = p_full.vector(vol_rs_21_m)
    overnight_share_21 = np.clip((on_21 ** 2) / np.maximum(yz_21 ** 2, 1e-10), 0.0, 1.0)

    # 4. Liquidity 15f features
    x_liq_base = liq_features.features(p_full)
    impact_m = p_full.matrix("amihud_illiquidity")
    spread_m = p_full.matrix("hl_spread")
    imp_levels = {
        n: p_full.vector(liq_targets.composite(_trailing(impact_m, n), _trailing(spread_m, n)))
        for n in (5, 21, 63)
    }

    # 5. Delivery 24f features
    x_del_base = deliv_features.features(p_full)
    _, dcur = deliv_targets.targets(p_full)
    deliv_m = p_full.matrix("delivery_pct")
    d5 = p_full.vector(_trailing(deliv_m, 5, "mean", min_periods=3))
    d21 = p_full.vector(_trailing(deliv_m, 21, "mean", min_periods=10))
    d60 = p_full.vector(_trailing(deliv_m, 60, "mean", min_periods=20))
    ds21 = p_full.vector(_trailing(deliv_m, 21, "std", min_periods=10))
    ds60 = p_full.vector(_trailing(deliv_m, 60, "std", min_periods=20))
    cs_med = (
        pd.DataFrame({"d": raw["date"], "dc": dcur})
        .groupby("d")["dc"]
        .transform("median")
        .to_numpy(dtype=np.float32)
    )

    out = raw.copy()
    extra = {
        "rv20": rv20.astype(np.float32),
        "rv60": rv60.astype(np.float32),
        "yz_5": yz_5.astype(np.float32),
        "yz_21": yz_21.astype(np.float32),
        "yz_63": yz_63.astype(np.float32),
        "vol_o_21": vol_o_21.astype(np.float32),
        "vol_c_21": vol_c_21.astype(np.float32),
        "vol_rs_21": vol_rs_21.astype(np.float32),
        "overnight_share_21": overnight_share_21.astype(np.float32),
        "on_rms_5": on_5.astype(np.float32),
        "on_rms_21": on_21.astype(np.float32),
        "on_rms_60": on_60.astype(np.float32),
        "on_down_21": on_down_21.astype(np.float32),
        "on_down_60": on_down_60.astype(np.float32),
        "on_5_60_ratio": np.clip(on_5 / np.maximum(on_60, 1e-5), 0.1, 10.0).astype(np.float32),
        "gap_neg1pct_cnt5": gap_neg1pct_cnt5.astype(np.float32),
        "close_loc_in_range": close_loc.astype(np.float32),
        "on_to_total_vol": np.clip(on_21 / np.maximum(vol20_daily, 1e-5), 0.0, 5.0).astype(np.float32),
        "impact_5": imp_levels[5].astype(np.float32),
        "impact_21": imp_levels[21].astype(np.float32),
        "impact_63": imp_levels[63].astype(np.float32),
        "impact_5_vs_21": (imp_levels[5] - imp_levels[21]).astype(np.float32),
        "impact_21_vs_63": (imp_levels[21] - imp_levels[63]).astype(np.float32),
        "zero_return_21d": x_liq_base["zero_return_21d"].to_numpy(dtype=np.float32),
        "del_5_21_ratio": np.clip(d5 / np.maximum(d21, 1.0), 0.1, 5.0).astype(np.float32),
        "del_21_60_ratio": np.clip(d21 / np.maximum(d60, 1.0), 0.1, 5.0).astype(np.float32),
        "del_std_21d": np.nan_to_num(ds21, nan=0.0).astype(np.float32),
        "del_zscore_60d": np.clip((d5 - d60) / np.maximum(ds60, 1.0), -5.0, 5.0).astype(np.float32),
        "del_cur_level": dcur.astype(np.float32),
        "del_dist_to_thresh": (dcur - DELIVERY_THRESHOLD_PCT).astype(np.float32),
        "mkt_del_med": cs_med.astype(np.float32),
        "rel_del_vs_mkt": (dcur - cs_med).astype(np.float32),
    }
    for col in x_del_base.columns:
        if col not in out.columns and col not in extra:
            extra[col] = x_del_base[col].to_numpy(dtype=np.float32)
    for k, v in extra.items():
        out[k] = v
    return out


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, allow_nan=False, indent=2) + "\n").encode()
    if path.is_file() and path.read_bytes() == raw:
        return sha256(raw).hexdigest()
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return sha256(raw).hexdigest()


def run_daily_six_engine_inference(
    features_df: pd.DataFrame,
    market_date: str,
    output_dir: Path,
    registry: Optional[SixEngineRegistry] = None,
    feature_version: str = "corrected_v1",
) -> Dict[str, Any]:
    """Execute exactly the six approved engines for a single market date and publish atomically."""
    t0 = time.perf_counter()
    reg = registry or SixEngineRegistry()
    day_ts = pd.Timestamp(market_date)
    day_df = features_df.loc[pd.to_datetime(features_df["date"]) == day_ts].copy()
    if day_df.empty:
        raise RegistryError(f"No rows available for market_date={market_date}")
    if day_df["symbol"].duplicated().any():
        raise RegistryError(f"Duplicate symbols on market_date={market_date}")
    day_df = day_df.sort_values("symbol").reset_index(drop=True)

    union_cols = sorted({c for eid in APPROVED_ENGINE_IDS for c in reg.engine_spec(eid)["features"]})
    missing_cols = [c for c in union_cols if c not in day_df.columns]
    if missing_cols:
        raise RegistryError(f"Missing required feature columns: {missing_cols}")

    col_map = {
        "overall_volatility_v1": "overall_volatility",
        "overnight_volatility_v1": "overnight_volatility",
        "liquidity_risk_v1": "liquidity_risk",
        "settlement_delivery_v1": "settlement_delivery",
        "downside_floor_v1": "downside_floor",
        "return_ranking_v1": "return_ranking_score",
    }

    out = pd.DataFrame({
        "date": market_date,
        "symbol": day_df["symbol"].astype(str),
        "liquid": day_df["liquid"].astype(bool) if "liquid" in day_df.columns else False,
    })

    engine_eligibility: Dict[str, int] = {}
    excluded_reasons: Dict[str, List[str]] = {}
    any_eligible = False

    for eid in APPROVED_ENGINE_IDS:
        fcols = reg.engine_spec(eid)["features"]
        emask = np.isfinite(day_df[fcols].to_numpy(dtype=np.float64)).all(axis=1)
        count = int(emask.sum())
        engine_eligibility[eid] = count
        col_name = col_map[eid]
        out[col_name] = np.nan
        if count > 0:
            any_eligible = True
            preds = reg.predict(eid, day_df.loc[emask].reset_index(drop=True))
            out.loc[emask, col_name] = preds
        for sym in day_df.loc[~emask, "symbol"].astype(str).tolist():
            excluded_reasons.setdefault(sym, []).append(f"{eid}:non_finite_features")

    if not any_eligible:
        raise RegistryError(f"Zero eligible securities across all six engines on market_date={market_date}")

    if set(reg.loaded_model_identities) != {reg.engine_spec(eid)["artifact_identity"] for eid in APPROVED_ENGINE_IDS}:
        raise RegistryError("Loaded model identities do not match the approved six-model allowlist")

    # Build Full-Universe and Liquid-400 rankings from the single return_ranking_v1 score
    rank_valid = out["return_ranking_score"].notna()
    out["return_rank_full"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if rank_valid.any():
        out.loc[rank_valid, "return_rank_full"] = (
            out.loc[rank_valid, "return_ranking_score"].rank(ascending=False, method="first").astype("Int64")
        )
    liq_mask = out["liquid"].to_numpy() & rank_valid.to_numpy()
    out["return_rank_liquid"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if liq_mask.any():
        out.loc[liq_mask, "return_rank_liquid"] = (
            out.loc[liq_mask, "return_ranking_score"].rank(ascending=False, method="first").astype("Int64")
        )

    snap_dir = Path(output_dir) / market_date
    snap_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = snap_dir / "predictions.parquet"
    tmp_pq = snap_dir / ".predictions.parquet.tmp"
    out.to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, parquet_path)

    duration = round(time.perf_counter() - t0, 4)
    snapshot_id = f"{market_date}-{reg.manifest['release_version']}"
    fully_eligible = int(len(day_df) - len(excluded_reasons))
    metadata = {
        "snapshot_id": snapshot_id,
        "market_date": market_date,
        "data_cutoff": market_date,
        "feature_version": feature_version,
        "model_release_version": reg.manifest["release_version"],
        "model_artifact_hashes": {
            eid: reg.engine_spec(eid)["sha256"] for eid in APPROVED_ENGINE_IDS
        },
        "loaded_model_identities": list(reg.loaded_model_identities),
        "total_securities": int(len(day_df)),
        "eligible_securities": fully_eligible,
        "engine_eligibility": engine_eligibility,
        "predictions_generated": int(sum(engine_eligibility.values())),
        "excluded_securities": int(len(excluded_reasons)),
        "excluded_reasons": excluded_reasons,
        "inference_duration_sec": duration,
        "publication_status": "PUBLISHED_RELEASE_CANDIDATE",
        "predictions_sha256": sha256(parquet_path.read_bytes()).hexdigest(),
    }
    _atomic_write_json(snap_dir / "run_metadata.json", metadata)
    return metadata
