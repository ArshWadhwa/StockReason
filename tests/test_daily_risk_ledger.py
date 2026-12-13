from datetime import UTC, datetime, timedelta
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import api.risk_modules as dashboard
from scripts.quant_integration import daily_risk_ledger as ledger


def record(key="raw_downside_floor", **kwargs):
    created = datetime(2026, 12, 13, 14, tzinfo=UTC)
    params = dict(name=key, rows=[{"symbol": "ONE", "prediction": -.1, "baselines": {"reference": -.2}},
                                 {"symbol": "TWO", "prediction": -.1, "baselines": {"reference": -.2}}],
                  source={}, cutoff=created-timedelta(hours=1), created=created, dates=["2026-12-11"])
    params.update(kwargs)
    return ledger.module_record(**params)


def test_idempotent_daily_bundle(tmp_path):
    accepted = SimpleNamespace(day="2026-12-11", manifest_hash="digest", sessions=["2026-12-11"])
    def capture():
        return {"snapshot_date": accepted.day, "modules": {"raw_downside_floor": record()}, "unavailable": {}}
    def never(*args):
        pytest.fail("A pending receipt cannot be settled")
    created, status = ledger.daily(accepted, tmp_path, capture, never)
    dest = tmp_path / "receipts" / "2026-12-11.json"
    before = dest.read_bytes(), dest.stat().st_mtime_ns
    assert created and status["receipt_count"] == 1
    created2, second = ledger.daily(accepted, tmp_path, never, never)
    assert not created2 and second == status
    assert (dest.read_bytes(), dest.stat().st_mtime_ns) == before
    assert second["current_receipt_sha256"] == ledger.digest(dest)


def test_causality_strict_for_both_fences():
    target = ledger.realized_at("2026-12-14", 1)
    kwargs = {"dates": ["2026-12-11", "2026-12-14"], "threshold": -.02}
    with pytest.raises(ValueError, match="time boundary"):
        record("gap_1d", created=target, **kwargs)
    with pytest.raises(ValueError, match="time boundary"):
        record("gap_1d", cutoff=target, created=target-timedelta(minutes=1), **kwargs)
    good = record("gap_1d", created=target-timedelta(minutes=1), **kwargs)
    assert good["target_realization_at"] == target.isoformat()
    assert good["forecast_created_at_ist"].endswith("+05:30")


def test_settlement_compares_only_exact_aligned_outcomes_and_counts_missing():
    sessions = [(datetime(2026, 12, 11)+timedelta(days=i)).date().isoformat() for i in range(43)]
    rows = [{"symbol": "ONE", "prediction": -.1, "baselines": {"reference": -.2}},
            {"symbol": "TWO", "prediction": -.1, "baselines": {"reference": -.2}},
            {"symbol": "THREE", "prediction": -.1, "baselines": {"reference": -.2}}]
    receipts = []
    for offset in (0, 1, 21):
        capture = datetime(2026, 12, 13, 14, tzinfo=UTC)+timedelta(days=offset)
        r = record(rows=rows, created=capture, cutoff=capture-timedelta(hours=1), dates=sessions[offset:])
        receipts.append(({"snapshot_date": sessions[offset], "modules": {"raw_downside_floor": r},
                          "unavailable": {}}, "verified"))
    def outcomes(key, start, end):
        assert key == "raw_downside_floor" and end == sessions[sessions.index(start)+21]
        return {"ONE": -.15, "TWO": float("nan")}
    status = ledger.settle(receipts, sessions, outcomes)
    assert status["modules"]["raw_downside_floor"]["non_overlapping_matured_windows"] == 2
    first = status["receipts"][0]["modules"]["raw_downside_floor"]
    assert first["status"] == "matured" and first["matched_rows"] == 1 and first["missing_outcomes"] == 2
    assert first["metrics"]["model"]["coverage"] == 0 and first["metrics"]["reference"]["coverage"] == 1
    assert first["metrics"]["reference"]["model_on_same_rows"]["coverage"] == 0


def test_late_import_with_unknown_session_does_not_earn_credit():
    capture = datetime(2026, 12, 14, 5, tzinfo=UTC)
    r = record("gap_1d", created=capture, dates=["2026-12-11"], threshold=-.02)
    assert r["target_realization_at"] is None and r["causality"] == "awaiting_exact_target_session"
    status = ledger.settle([({"snapshot_date": "2026-12-11", "modules": {"gap_1d": r}, "unavailable": {}}, "sha")],
                           ["2026-12-11", "2026-12-14"], lambda *args: pytest.fail("Late forecast counted"))
    assert status["receipts"][0]["modules"]["gap_1d"]["status"] == "captured_too_late"
    assert status["modules"]["gap_1d"]["non_overlapping_matured_windows"] == 0


def test_risk_evidence_contract():
    application = FastAPI()
    application.include_router(dashboard.router)
    response = TestClient(application).get("/api/v2/risk-evidence")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["badges"]["raw_downside_floor"] == "Forward validation"
    assert data["badges"]["portfolio_risk_budget"] == "Descriptive comparison"
    assert data["floor"]["data"]["rows"] == 795704
    assert abs(data["delivery"]["data"]["brier_skill"]-.2472) < .0001
    assert abs(data["liquidity"]["data"]["brier_skill"]-.1971) < .0001
    assert len(data["deferred"]) == 5


def test_11_dec_accepted_dashboard_contract(monkeypatch):
    value = os.environ.get("STOCKREASON_TEST_REAL_RISK_LEDGER")
    if value is None:
        pytest.skip("Use the verified local 11 December ledger to check real cohorts.")
    folder = Path(value)
    monkeypatch.setenv("STOCKREASON_RISK_LEDGER", str(folder))
    status = ledger.read(folder / "forward_status.json")
    assert status["available_through"] == "2026-12-11"
    store = SimpleNamespace(verified=lambda: {"as_of": "2026-12-11"}, bundle=Path("/test/risk_bundle"))
    monkeypatch.setattr(dashboard, "_store", lambda request: store)
    monkeypatch.setattr(dashboard, "digest", lambda file: status["snapshot_sha256"])
    app = FastAPI()
    app.include_router(dashboard.router)
    response = TestClient(app).get("/api/v2/risk-modules")
    assert response.status_code == 200
    data = response.json()["data"]
    assert (data["breadth_count"], data["joint_risk_count"], data["lookback_count"]) == (1273, 1236, 37)
    assert sum(r["daily_rms_return"] is None and r["raw_return_floor"] is None for r in data["rows"]) == 37
    assert data["badges"]["raw_downside_floor"] == "Forward validation"
    assert data["forward"]["sessions_matured"] == 0
    assert set(data["rows"][0]) == {"symbol", "settlement_delivery_probability", "liquidity_probability",
        "daily_rms_return", "raw_return_floor", "volatility_rank", "breakout_watch", "volume_ratio", "missing_lookback"}
    assert all(math.isfinite(v) for row in data["rows"] for v in row.values() if isinstance(v, (int, float)))
    text = "\n".join((dashboard.ROOT / "frontend/src/dashboard" / name).read_text()
                     for name in ("RiskModules.tsx", "Stock.tsx", "display.ts"))
    assert "Retrospective historical diagnostic" in text and "delivered versus intraday-netted turnover" in text
    assert "Insufficient trailing lookback history" in text
    json.dumps(data, allow_nan=False)


def test_altered_or_out_of_date_scores_do_not_load(tmp_path):
    chart = tmp_path / "forward_status.json"
    ledger.dump(chart, {"available_through": "2026-12-10", "snapshot_sha256": "different"})
    with pytest.raises(ValueError, match="awaiting scores"):
        dashboard.local_scores(tmp_path, "2026-12-11", "expected")
    ledger.dump(chart, {"available_through": "2026-12-11", "snapshot_sha256": "expected",
                        "current_receipt_sha256": "unverified"})
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts" / "2026-12-11.json").write_text("{}")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        dashboard.local_scores(tmp_path, "2026-12-11", "expected")
