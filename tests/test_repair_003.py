from fastapi.testclient import TestClient
from api.main import app


def test_public_watchlist_has_no_recommendations_or_probabilities():
    client = TestClient(app)
    for path in ['/api/stocks/RELIANCE/signal', '/api/signals/ranked?include_all=true',
                 '/api/digest/daily', '/api/stocks/RELIANCE/predictions']:
        response = client.get(path)
        assert response.status_code == 200
        payload = response.json()
        rows = payload if isinstance(payload, list) else [payload]
        assert rows
        for row in rows:
            assert row['status'] == 'research_only'
            assert not {'signal', 'prob_up', 'prob_up_calibrated', 'signal_score'} & row.keys()
