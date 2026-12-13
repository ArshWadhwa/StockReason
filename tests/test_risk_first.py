import json
import os

from fastapi.testclient import TestClient
import pytest

from api.risk_first import instrument, rank_on_scale, screener_payload


def test_etf_identity_requires_fund_isin_and_liquid_or_debt_marker():
    assert instrument("LIQUID1", "Kotak AMC", "INF174KA1LV5") == "liquid_debt"
    assert instrument("SBI10YGILT", None, "INF200KA1JT1") == "liquid_debt"
    assert instrument("MON100", "Nasdaq ETF", "INF00000TEST") == "fund"
    assert instrument("LIQUIDCO", "Liquid Industrial Chemicals", "INE00000TEST") is None
    assert instrument("UNKNOWN", None, None) is None


def test_volatility_scale_and_eligibility_join_preserve_frozen_values():
    risk = {"rows": [{"symbol": "INTERARCH", "volatility_rank": 1, "daily_rms_return": .045},
                     {"symbol": "OTHER", "volatility_rank": None, "daily_rms_return": None}],
            "volatility_rank_size": 1236}
    ranks = [{"symbol": key, "name": key, "rank": order, "quintile": 5}
             for order, key in enumerate(["INTERARCH", "OTHER", "NO_RISK"], 1)]
    payload = screener_payload(risk, ranks, {"OTHER": "liquid_debt"}, "2026-12-11")
    first, second = payload["rows"]
    assert first["volatility_percentile"] == 100
    assert first["volatility_warning"]["date"] == "2026-11-25"
    assert first["daily_rms_return"] == .045
    assert second["instrument"] == "liquid_debt" and second["volatility_percentile"] is None
    assert rank_on_scale(1236, 1236) == 0
    assert rank_on_scale(1, 1) is None
    assert risk["rows"][0] == {"symbol": "INTERARCH", "volatility_rank": 1, "daily_rms_return": .045}


def test_real_risk_first_routes(monkeypatch):
    folder = os.getenv("STOCKREASON_TEST_REAL_RISK_LEDGER")
    if not folder:
        pytest.skip("Requires the verified December 11 ledger.")
    from api.main import app

    monkeypatch.setenv("STOCKREASON_RISK_LEDGER", folder)
    client = TestClient(app)
    for path in ("risk-modules","risk-screener","risk-screener?cohort=liquid","risk-forward",
                 "risk-evidence","evidence","stocks/INTERARCH"):
        answer = client.get(f"/api/v2/{path}")
        assert answer.status_code == 200, (path, answer.text)
        json.dumps(answer.json(), allow_nan=False)
    full = client.get("/api/v2/risk-screener").json()["data"]
    assert len(full["rows"]) == full["breadth_count"] == 1273
    assert full["joint_risk_count"] == 1236 and full["lookback_count"] == 37
    funds = {r["symbol"] for r in full["rows"] if r["instrument"] == "liquid_debt"}
    assert {"LIQUIDPLUS","LIQUID1","LIQUIDCASE","LIQUIDADD"} <= funds
    assert len(client.get("/api/v2/risk-screener?cohort=liquid").json()["data"]["rows"]) == 400
    ledger = client.get("/api/v2/risk-forward").json()["data"]
    assert ledger["summary"]["non_overlapping_matured_windows"] == 0
    assert ledger["summary"]["first_receipt_at_ist"].startswith("2026-12-13T19:24")

def test_search_fund_definition_warning_and_frozen_weights(monkeypatch):
    folder = os.getenv("STOCKREASON_TEST_REAL_RISK_LEDGER")
    if not folder:
        pytest.skip("Requires a verified accepted risk ledger")
    from api.main import app
    monkeypatch.setenv("STOCKREASON_RISK_LEDGER", folder)
    client = TestClient(app)
    search = client.get("/api/v2/search-index")
    assert search.headers["content-encoding"] == "gzip"
    assert int(search.headers["content-length"]) < 60000
    index = search.json()["data"]
    assert len(index) == 1284 and set(index[0]) == {"symbol","name","liquid","close","quintile","instrument","has_warning"}
    liquid = client.get("/api/v2/risk-screener?cohort=liquid").json()["data"]
    assert liquid["hidden_liquid_debt_count"] == 4
    assert liquid["all_fund_count"] == 5
    assert liquid["median_raw_return_floor"] < 0
    stock = client.get("/api/v2/stocks/INTERARCH").json()["data"]
    assert sorted(stock["volatility_warning"]["affected_modules"]) == ["downside_floor","liquidity","model_rank","volatility"]
    assert any(r["date"] < stock["rank_history_warning_from"] for r in stock["history"])
    assert any(r["type"] == "split" for r in stock["corporate_actions"])
    forward = client.get("/api/v2/risk-forward").json()["data"]
    assert len(forward["modules"]) == 11 and len(forward["receipts"][-1]["modules"]) == 9
    assert not forward["modules"]["delivery_churn"]["reusable_frozen_weights"]
    assert forward["modules"]["raw_downside_floor"]["reusable_frozen_weights"]
    assert forward["snapshot_matched"] and len(forward["current_receipt_sha256"]) == 64
