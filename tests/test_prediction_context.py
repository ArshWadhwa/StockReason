import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.prediction_context import verified_predictions
from scripts.quant_integration.daily_risk_ledger import digest


def test_prediction_receipt_fails_closed_after_a_cache_hit(tmp_path):
    day = "2026-12-11"
    snapshot = "test-snapshot"
    folder = tmp_path / "receipts"
    folder.mkdir()
    path = folder / f"{day}.json"
    receipt = {"snapshot_date": day, "snapshot_sha256": snapshot, "modules": {}, "unavailable": {}}
    path.write_text(json.dumps(receipt))
    pointer = {
        "available_through": day, "snapshot_sha256": snapshot,
        "current_receipt_sha256": digest(path),
    }
    (tmp_path / "forward_status.json").write_text(json.dumps(pointer))
    assert verified_predictions(tmp_path, day, snapshot)[0] == pointer["current_receipt_sha256"]
    path.write_text(json.dumps({**receipt, "unavailable": {"delivery_churn": "Changed"}}))
    with pytest.raises(ValueError, match="Checksum"):
        verified_predictions(tmp_path, day, snapshot)


def test_saved_dossier_and_comparison_keep_receipt_values(monkeypatch):
    folder = os.getenv("STOCKREASON_TEST_REAL_RISK_LEDGER")
    if not folder:
        pytest.skip("Requires the verified December 11 ledger")
    from api.main import app
    monkeypatch.setenv("STOCKREASON_RISK_LEDGER", folder)
    client = TestClient(app)
    answer = client.get("/api/v2/stocks/TCS/predictions")
    assert answer.status_code == 200
    envelope = answer.json()
    data = envelope["data"]
    raw = json.loads((Path(folder) / "receipts" / f"{envelope['as_of']}.json").read_text())
    for name, module in raw["modules"].items():
        row = next(r for r in module["rows"] if r["symbol"] == "TCS")
        assert data["modules"][name]["prediction"] == row["prediction"]
        assert data["modules"][name]["baselines"] == row["baselines"]
    assert data["modules"]["beta_60d"]["prediction"] is None
    assert data["modules"]["beta_126d"]["prediction"] is None
    assert sum(data["ownership"].values()) == pytest.approx(100)
    assert data["ownership"]["dii_pct"] > 0
    compare = client.get("/api/v2/compare?symbols=TCS,INTERARCH&cohort=liquid").json()
    assert compare["current_receipt_sha256"] == envelope["current_receipt_sha256"]
    first, affected = compare["data"]
    assert first["normalized_prices"][0]["value"] == 100
    assert affected["cohort"] == "full"
    assert affected["rank"] is None and affected["rank_history"]
    assert affected["modules"]["raw_downside_floor"]["status"] == "under_review"
    assert all(point["date"] < affected["anomaly_date"] for point in affected["rank_history"])
    assert client.get("/api/v2/compare?symbols=A,B,C,D,E").status_code == 422
