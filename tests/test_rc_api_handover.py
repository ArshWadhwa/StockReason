"""The development API must serve saved six-engine candidate values, not incumbent scores."""

from fastapi.testclient import TestClient
import pandas as pd

from api.main import app
from api.rc_snapshot import FIELDS, load


def test_candidate_endpoints_match_saved_predictions():
    metadata, _, frame = load()
    with TestClient(app) as client:
        full = client.get('/api/v2/rankings?cohort=full')
        liquid = client.get('/api/v2/rankings?cohort=liquid')
        screener = client.get('/api/v2/risk-screener?cohort=full')
        assert full.status_code == liquid.status_code == screener.status_code == 200
        assert len(full.json()['data']['rows']) == 1120
        assert len(liquid.json()['data']['rows']) == 345
        assert len(screener.json()['data']['rows']) == 1120
        for response in (full, liquid, screener):
            assert response.json()['snapshot_id'] == metadata['snapshot_id']
            assert response.json()['qualification'] == 'release_candidate_prospective_pending'
        for symbol in ('360ONE', '20MICRONS'):
            row = frame.loc[symbol]
            result = client.get(f'/api/v2/stocks/{symbol}/predictions')
            assert result.status_code == 200
            assert result.json()['as_of'] == metadata['market_date']
            engines = result.json()['data']['engines']
            for engine, column in FIELDS.items():
                expected = None if pd.isna(row[column]) else float(row[column])
                assert engines[engine]['value'] == expected
