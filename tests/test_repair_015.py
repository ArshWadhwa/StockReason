from fastapi.testclient import TestClient
from api.main import app


def test_cors_and_forecast_input_reject_invalid_requests():
    client = TestClient(app)
    response = client.options('/api/health', headers={
        'Origin': 'https://untrusted.example', 'Access-Control-Request-Method': 'GET',
    })
    assert response.status_code == 400
    assert 'access-control-allow-origin' not in response.headers
    for value in [{'model_type': 'bogus'}, {'reference_date': '2024-02-30'}, {'symbol': 'invalid symbol'}]:
        payload = dict(symbol='TCS', current_price=100)
        payload.update(value)
        assert client.post('/api/forecast', json=payload).status_code == 422
