import json
from pathlib import Path

from scripts import sync_hf_data, upload_models


def test_prepare_staging_bundle_includes_latest_experimental_and_legacy(tmp_path):
    staging = tmp_path / "staging"
    upload_models.prepare_staging_bundle(staging, models_dir=Path("models"))

    assert (staging / "artifact_manifest.json").is_file()
    assert (staging / "excess_classifier_21d.txt").is_file()
    assert (staging / "excess_calibration_21d.json").is_file()
    assert (staging / "lightgbm_21d.txt").is_file()
    assert (staging / "catboost_21d.cbm").is_file()
    assert (staging / "lightgbm" / "model.txt").is_file()
    assert (staging / "catboost" / "model.cbm").is_file()
    assert any((staging / "experimental").rglob("*"))

    checksums = json.loads((staging / "checksums.json").read_text())
    assert "artifact_manifest.json" in checksums
    assert "excess_classifier_21d.txt" in checksums


def test_ensure_datasets_ready_skips_when_present_or_offline(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    (data_dir / "refresh").mkdir(parents=True)
    (data_dir / "processed" / "p.parquet").write_bytes(b"1")
    (data_dir / "refresh" / "r.json").write_text("{}")

    assert sync_hf_data.ensure_datasets_ready(data_dir=data_dir) is True

    empty_dir = tmp_path / "empty_data"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert sync_hf_data.ensure_datasets_ready(data_dir=empty_dir) is False


def test_ensure_datasets_ready_downloads_on_fresh_instance(tmp_path, monkeypatch):
    empty_dir = tmp_path / "fresh_data"
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("STOCKREASON_HF_BOOTSTRAP", "1")

    called = {}

    def fake_snapshot_download(repo_id, repo_type, local_dir, token=None):
        called["repo_id"] = repo_id
        called["repo_type"] = repo_type
        (Path(local_dir) / "processed").mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "refresh").mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "processed" / "p.parquet").write_bytes(b"ok")
        (Path(local_dir) / "refresh" / "r.json").write_text("{}")
        return local_dir

    monkeypatch.setattr(sync_hf_data, "snapshot_download", fake_snapshot_download)
    ok = sync_hf_data.ensure_datasets_ready(data_dir=empty_dir, repo_id="owner/stockreason-data", token="hf_test")
    assert ok is True
    assert called == {"repo_id": "owner/stockreason-data", "repo_type": "dataset"}
