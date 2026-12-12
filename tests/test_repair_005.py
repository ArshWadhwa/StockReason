import pandas as pd
from api import data_hub
from fastapi.testclient import TestClient
from api.main import app


def test_stale_health_and_replaced_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(data_hub, 'DATA_PROCESSED_DIR', tmp_path)
    path = tmp_path / 'price_features.parquet'
    hub = data_hub.StockReasonDataHub()
    pd.DataFrame({'date': ['2021-01-01'], 'ticker': ['X'], 'close': [2]}).to_parquet(path)
    assert hub.get_latest_date_str() == '2021-01-01'
    candidate = tmp_path / 'candidate.parquet'
    pd.DataFrame({'date': ['2021-01-02'], 'ticker': ['X'], 'close': [3]}).to_parquet(candidate)
    candidate.replace(path)
    assert hub.get_latest_date_str() == '2021-01-02'
    assert hub.dataset_manifest()['price_features']['row_count'] == 1
    assert TestClient(app).get('/api/health').json()['status'] == 'DEGRADED'
