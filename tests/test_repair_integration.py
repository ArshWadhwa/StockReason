"""Synthetic data availability and API report contract fixtures."""
from fastapi.testclient import TestClient
from api.main import app
from api.data_hub import StockReasonDataHub
import pandas as pd


def test_model_report_does_not_fill_unmeasured_performance():
    report = TestClient(app).get('/api/model/report').json()
    assert report['backtest'] is None and report['calibration'] is None
    assert report['metrics']['brier'] is None
    assert report['metrics']['rank_ic_ci_95'] is None


def test_missing_market_context_has_no_invented_regime():
    hub = StockReasonDataHub()
    hub._price_features = pd.DataFrame()
    hub._raw_prices = pd.DataFrame()
    hub.get_index_df = lambda symbol: pd.DataFrame()
    context = hub.get_market_overview()
    assert context['market_regime'] is None
    assert all(metric['value'] is None for metric in context['macro'])


def test_archived_forecast_and_quote_have_independent_origins():
    data = TestClient(app).get('/api/stocks/TCS/predictions').json()
    assert data['forecast_origin_date'] == '2026-09-07'
    assert data['price_origin_date'] == '2026-09-07'


def test_incomplete_checkpoint_is_refused(tmp_path):
    from src.inference.releases import ReleaseError, read_completed_evaluation
    import pytest
    checkpoint = tmp_path / 'evaluation.json'
    checkpoint.write_text('{"status":"incomplete","overall":{}}')
    with pytest.raises(ReleaseError, match='Incomplete'):
        read_completed_evaluation(checkpoint)
    checkpoint.write_text('{"status":"complete","overall":{"fixture":{}}}')
    assert read_completed_evaluation(checkpoint)['status'] == 'complete'
