"""Regression coverage for ranking data boundaries and model alignment."""

import numpy as np
import pandas as pd

from src.evaluation.walk_forward import (
    REALIZED, TARGET, daily_statistics, purged_training, simulate_portfolios,
)
from src.features.market import liquid_universe
from src.inference.predictor import StockReasonPredictor, named_matrix
from src.models.training import normalize_return_features


def test_actual_realization_and_session_embargo():
    dates = pd.bdate_range('2024-01-01', periods=90)
    frame = pd.DataFrame({'date': dates[:45], REALIZED: dates[21:66], TARGET: 0.1})
    frame.loc[0, REALIZED] = dates[46]
    mask = purged_training(frame, dates[45], dates)
    assert not mask[0]
    assert mask[23]
    assert not mask[24]


def test_liquidity_membership_uses_trailing_window_only():
    dates = pd.bdate_range('2024-01-01', periods=63)
    frame = pd.DataFrame([(day, symbol) for day in dates for symbol in ['A', 'B', 'C']],
                         columns=['date','symbol'])
    frame = frame.assign(close=22.0, is_prolonged_suspension=False,
                         turnover=frame.symbol.map({'A':100,'B':90,'C':1000}))
    frame.loc[frame.symbol.eq('C'),'close'] = 19.99
    frame.loc[frame.date.gt(dates[59])&frame.symbol.eq('B'),'turnover'] = 10000
    selected = liquid_universe(frame, limit=1)
    assert frame.loc[selected & frame.date.eq(dates[59]),'symbol'].tolist() == ['A']


def test_formation_uses_observable_names_before_reading_labels():
    frame = pd.DataFrame({
        'date': pd.Timestamp('2024-01-15'), 'symbol': [str(i) for i in range(10)],
        TARGET: np.linspace(-.3,.3,10), 'execution_return': np.linspace(-.3,.3,10),
    })
    frame.loc[9,[TARGET,'execution_return']] = np.nan
    _, orders = daily_statistics(frame, np.arange(10), {frame.date.iloc[0]})
    assert list(orders[0][1].index) == ['9']
    simulation = simulate_portfolios(orders)
    assert simulation.long_missing.iloc[0] == 1
    np.testing.assert_allclose(simulation.long_net.iloc[0], -.0025)


def test_named_schema_preserves_missing_values():
    frame = pd.DataFrame({'close':[10.,100.],'macd_diff':[.3,3.],
                          'free_cash_flow':[4.,np.nan],'revenue_from_operations':[20.,30.]})
    x = normalize_return_features(frame)
    m = named_matrix(x,['fcf_to_revenue','macd_pct'])
    np.testing.assert_allclose(m.macd_pct,[.03,.03])
    assert np.isnan(m.fcf_to_revenue.iloc[1])
    assert named_matrix(x,['Column_0']) is None
    assert named_matrix(x,['pe_ratio']) is None


def test_unapproved_model_abstains():
    frame = pd.DataFrame({'date':[pd.Timestamp('2024-01-15')], 'symbol':['A'], 'liquid':[True]})
    out = StockReasonPredictor().rank_dataframe(frame)
    assert out.signal.iloc[0] == 'ABSTAIN'
    assert pd.isna(out.probability_positive_excess_return.iloc[0])


def test_data_hub_uses_only_same_date_named_snapshot(tmp_path, monkeypatch):
    from api import data_hub

    monkeypatch.setattr(data_hub, "MODELS_DIR", tmp_path)
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-15"]),
        "symbol": pd.Categorical(["RELIANCE"]),
        "close": [100.0],
        "pe_ratio": [np.nan],
        "macd_pct": [0.03],
    })
    frame.to_parquet(tmp_path / "features_latest.parquet")
    import json
    from hashlib import sha256
    from src.inference.releases import REQUIRED

    for name in REQUIRED - {"features_latest.parquet"}:
        (tmp_path / name).write_text("synthetic bundle member")
    manifest = {"artifacts": {
        name: {"sha256": sha256((tmp_path / name).read_bytes()).hexdigest()} for name in REQUIRED
    }}
    (tmp_path / "artifact_manifest.json").write_text(json.dumps(manifest))

    hub = data_hub.StockReasonDataHub()
    features = hub.get_latest_features_for_model("RELIANCE.NS", ["macd_pct","pe_ratio"], "2024-01-15", 100)
    assert features["macd_pct"] == .03
    assert np.isnan(features["pe_ratio"])
    assert hub.get_latest_features_for_model("RELIANCE.NS", ["macd_pct"], "2024-01-14", 100) is None
    assert hub.get_latest_features_for_model("RELIANCE.NS", ["Column_0"], "2024-01-15", 100) is None
    assert hub.get_latest_features_for_model("RELIANCE.NS", ["macd_pct"], "2024-01-15", 110) is None


def test_unversioned_annual_source_is_excluded(tmp_path):
    from src.features.fundamental import load_and_clean_annual_fundamentals

    file = tmp_path / 'annual.csv'
    file.write_text('symbol,fy_end_year,period_type,xyear_notes\nA,2023,fiscal,filled_from_next_prior:cfo\n')
    assert load_and_clean_annual_fundamentals(str(file)).empty


def test_ownership_requires_observable_period_and_first_filing(tmp_path):
    from src.features.ownership import load_clean_shareholding_data

    filing = pd.DataFrame({
        'ticker': ['A']*4,
        'period': ['2023-12','2023-12','2023-12','2024-03'],
        'submission_date': ['15-Dec-2023','14-Jan-2024','22-Jan-2024',None],
        'source_filename': ['unknown']*4,
        'promoter_pct': [67,60,55,45],
        'fii_pct': [1]*4,
        'dii_pct': [2]*4,
        'public_pct': [37]*4,
    })
    path = tmp_path/'ownership.csv'
    filing.to_csv(path,index=False)
    observed = load_clean_shareholding_data(str(path))
    assert observed.promoter_pct.tolist() == [60]
    assert observed.publication_date.iloc[0] == pd.Timestamp('2024-01-15')


def test_vix_fill_is_independent_of_stock_row_order():
    from src.features.market import point_in_time_vix

    market = pd.DataFrame({
        'date': pd.to_datetime(['2024-01-15','2024-01-17']),
        'india_vix_level': [15.,24.],
    })
    dates = pd.Series(pd.to_datetime(['2024-01-17','2024-01-16','2024-01-14','2024-01-16']))
    values = point_in_time_vix(dates,market)
    np.testing.assert_allclose(values,[24.,15.,np.nan,15.],equal_nan=True)
