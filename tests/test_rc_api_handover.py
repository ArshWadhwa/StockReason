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

        meta = client.get('/api/v2/meta').json()
        expected_sha = meta['data']['manifest_hash']
        for path in (
            '/api/v2/compare?symbols=360ONE,20MICRONS&cohort=full',
            '/api/v2/watchlist-analytics?symbols=360ONE,20MICRONS&cohort=full',
            '/api/v2/market-pulse?cohort=full',
            '/api/v2/benchmark/nifty50',
        ):
            res = client.get(path)
            assert res.status_code == 200, (path, res.text)
            body = res.json()
            assert body['as_of'] == metadata['market_date']
            assert body['snapshot_sha256'] == expected_sha
            assert body.get('current_receipt_sha256') is None


def test_candidate_coverage_keeps_unranked_stocks_openable():
    with TestClient(app) as client:
        meta = client.get('/api/v2/meta').json()['data']
        lookup = client.get('/api/v2/search-index').json()['data']
        assert any(row['symbol'] == 'LT' for row in lookup)

        stock = client.get('/api/v2/stocks/LT?cohort=liquid')
        assert stock.status_code == 200
        detail = stock.json()['data']
        assert detail['identity']['symbol'] == 'LT'
        assert detail['ranked'] is None
        assert detail['prices']
        assert detail['quote']['close'] > 0
        assert detail['prediction']['engines']['overall_volatility_v1']['value'] > 0

        sparklines = client.get('/api/v2/sparklines?symbols=LT').json()
        assert sparklines['snapshot_sha256'] == meta['market_archive']['sha256']
        assert sparklines['data']['sparklines']['LT']['closes']

        risk = client.get('/api/v2/risk-screener?cohort=liquid').json()['data']
        best = min(risk['rows'], key=lambda row: row['rank'])
        assert best['quintile'] == 5
        assert best['percentile'] == 100
        assert best['volatility_percentile'] is not None


def test_widgets_share_verified_activity_and_current_ranks():
    with TestClient(app) as client:
        rows = client.get('/api/v2/risk-screener?cohort=liquid').json()['data']['rows']
        index = {row['symbol']: row for row in rows}
        flagged = [row for row in rows if row['breakout_watch']]
        assert flagged
        assert all(row['volume_ratio'] >= 2 and row['settlement_delivery_probability'] < .5 for row in flagged)

        pulse = client.get('/api/v2/market-pulse?cohort=liquid').json()['data']['movers']
        assert pulse['volume']
        assert all(index[row['symbol']]['volume_ratio'] == row['value'] for row in pulse['volume'])
        assert pulse['rank_leaders'][0]['value'] == index[pulse['rank_leaders'][0]['symbol']]['rank']

        compare = client.get('/api/v2/compare?symbols=LT,RELIANCE').json()['data']
        lt = compare[0]
        assert lt['symbol'] == 'LT' and lt['rank'] is None
        assert lt['activity']['ret_21d'] is not None
        assert lt['activity']['volume_ratio'] > 0
        assert lt['modules']['pairwise_risk_ranking']['baselines']['vol60'] > 0
