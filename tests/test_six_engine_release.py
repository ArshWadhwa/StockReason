"""Tests for the strict six-engine release candidate, registry, daily pipeline, and API."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.inference.daily_pipeline import run_daily_six_engine_inference
from src.inference.six_engine_registry import APPROVED_ENGINE_IDS, RegistryError, SixEngineRegistry


def _synthetic_feature_frame(reg: SixEngineRegistry, rows: int = 5, date: str = "2026-12-11") -> pd.DataFrame:
    union_cols = sorted({c for eid in APPROVED_ENGINE_IDS for c in reg.engine_spec(eid)["features"]})
    data = {c: np.full(rows, 0.02, dtype=np.float32) for c in union_cols}
    data["date"] = [pd.Timestamp(date)] * rows
    data["symbol"] = [f"SYM{i}" for i in range(rows)]
    data["liquid"] = [i < 3 for i in range(rows)]
    return pd.DataFrame(data)


def test_strict_six_engine_allowlist_and_identity_proof():
    reg = SixEngineRegistry()
    reg.load_all()
    assert reg.loaded_model_identities == [
        "vol_yz_own_p04_17f",
        "overnight_lgbm_huber_duan",
        "liquidity_p04_challenger_15f",
        "delivery_enh_hpo_raw",
        "downside_floor_loc_scale_lgb",
        "ranking_track_a_p04_t1_58f",
    ]
    for banned in ("gamma_vol_v1", "huber_range_v1", "har_vol_v1", "gap_1d_v1", "beta_60d_v1", "rank_xendcg_v1"):
        with pytest.raises(RegistryError):
            reg.load_engine(banned)


def test_wrong_feature_order_and_inf_rejected():
    reg = SixEngineRegistry()
    df = _synthetic_feature_frame(reg, rows=3)
    f17 = reg.engine_spec("overall_volatility_v1")["features"]
    with pytest.raises(RegistryError):
        reg.predict("overall_volatility_v1", df[list(reversed(f17))], require_exact_column_order=True)

    df_inf = df.copy()
    df_inf.loc[0, f17[0]] = np.inf
    with pytest.raises(RegistryError):
        reg.predict("overall_volatility_v1", df_inf)


def test_idempotent_daily_inference_and_output_domains(tmp_path: Path):
    reg = SixEngineRegistry()
    df = _synthetic_feature_frame(reg, rows=6, date="2026-12-11")
    m1 = run_daily_six_engine_inference(df, "2026-12-11", tmp_path, registry=reg)
    m2 = run_daily_six_engine_inference(df, "2026-12-11", tmp_path, registry=reg)
    assert m1["predictions_sha256"] == m2["predictions_sha256"]
    assert m1["eligible_securities"] == 6
    assert len(m1["loaded_model_identities"]) == 6

    preds = pd.read_parquet(tmp_path / "2026-12-11" / "predictions.parquet")
    assert (preds["overall_volatility"] > 0).all()
    assert (preds["overnight_volatility"] > 0).all()
    assert preds["liquidity_risk"].between(0.0, 1.0).all()
    assert preds["settlement_delivery"].between(0.0, 1.0).all()
    assert preds["return_rank_full"].tolist() == list(range(1, 7)) or set(preds["return_rank_full"]) == set(range(1, 7))
    assert preds.loc[preds["liquid"], "return_rank_liquid"].notna().all()
    assert preds.loc[~preds["liquid"], "return_rank_liquid"].isna().all()


def test_api_v2_engines_endpoint():
    from api.main import app

    client = TestClient(app)
    res = client.get("/api/v2/engines")
    assert res.status_code == 200
    payload = res.json()
    assert len(payload["domains"]) == 5
    assert len(payload["engines"]) == 6
    assert payload["prospective_windows_matured"] == 0
    assert payload["prospective_windows_required"] == 6
