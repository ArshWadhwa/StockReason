from api.data_hub import StockReasonDataHub
from fastapi.testclient import TestClient
from api.main import app
import pandas as pd


def test_risk_as_of_ignores_future_shock_and_reports_realization_boundary(monkeypatch):
    hub = StockReasonDataHub()
    data = hub.get_stock_history_df('TCS')
    cutoff = str(data.date.iloc[-30].date())
    monkeypatch.setattr(hub, 'get_stock_history_df', lambda ticker: data)
    original = hub.get_stock_risk_profile('TCS', as_of=cutoff)
    after = data.copy()
    after.loc[after.date > pd.Timestamp(cutoff), 'close'] *= 25
    monkeypatch.setattr(hub, 'get_stock_history_df', lambda ticker: after)
    hub._risk_cache.clear()
    assert hub.get_stock_risk_profile('TCS', as_of=cutoff) == original
    assert original['calibration_last_realization'] < original['evaluation_start']


def test_only_validated_risk_horizon_is_published():
    response = TestClient(app).post('/api/forecast', json=dict(
        symbol='TCS', current_price=100, horizon_days=5, reference_date='2025-12-01'))
    assert response.json()['price_prediction_interval_80'] is None
