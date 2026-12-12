from fastapi.testclient import TestClient
from api.main import app
from api.data_hub import StockReasonDataHub
import pandas as pd


def test_missing_history_is_not_neutral_or_current(monkeypatch):
    hub = StockReasonDataHub()
    hub._price_features = pd.DataFrame()
    hub._raw_prices = pd.DataFrame()
    assert hub.get_latest_date_str() is None
    assert hub.get_available_tickers() == []
    client = TestClient(app)
    assert client.get('/api/stocks/NO_SUCH_SYMBOL/sentiment').status_code == 404
    assert client.get('/api/stocks/NO_SUCH_SYMBOL/forecast?price=100').status_code == 404
