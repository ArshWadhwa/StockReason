"""Regression tests for research-only joins, publication timing and controls."""
import numpy as np
import pandas as pd
import pytest

from scripts.dataset_value.announcement_screen import announcement_features
from scripts.dataset_value.diagnostics import next_open_index
from scripts.dataset_value.features import (
    adjusted_labels, first_known_quarters, lag_previous_session, quarterly_signals,
)
from scripts.dataset_value.screen import interval, shuffle_within_date


def test_lag_disallows_stale_observation_and_same_day():
    dates=pd.date_range('2024-01-01',periods=3)
    frame=pd.DataFrame({'date':dates[[0,2,0,1]],'symbol':['A','A','B','B'],'value':[5,10,20,40]})
    actual=lag_previous_session(frame,dates,['value']).value
    assert actual.isna().tolist()==[True,True,True,False]
    assert actual.iloc[3]==20


def test_labels_use_exact_realization_and_same_security():
    sessions=pd.date_range('2024-01-01',periods=4)
    frame=pd.DataFrame({'date':sessions,'symbol':'A','isin':['X','X','Y','Y'],
                        'nominal':[.1,.2,.2,np.nan],'realized':[sessions[1],sessions[2],sessions[-1]+pd.Timedelta(days=1),pd.NaT],
                        'adj_close':[10,12,40,50]})
    result=adjusted_labels(frame)
    assert result.iloc[0]==pytest.approx(.2)
    assert result.iloc[1:].isna().all()


def test_quarter_loader_enforces_publication_and_point_in_time_mapping():
    raw=pd.DataFrame({
        'exchange_code':['A','A','BSE:100','BSE:101','A','A'],
        'quarter_end':['2023-12-31']*4+['2024-03-31']*2,
        'report_date':['2024-01-05','2024-01-08','2024-01-05','2024-01-05',None,'2024-03-29'],
        'basis':'consolidated',
        'revenue_inr':[100,999,110,100,100,100],
        'net_profit_inr':[15,70,20,10,10,10],
        'ebitda_inr':[20,70,pd.NA,10,10,10],
    })
    history=pd.DataFrame({'symbol':['A','B'],'isin':['X','Y'],
                          'valid_from':pd.to_datetime(['2020-01-01','2020-01-01']),
                          'valid_to':pd.to_datetime(['2024-03-31','2024-12-31'])})
    bse=history.assign(symbol=['101','100'],valid_to=pd.to_datetime(['2023-12-31','2024-12-31']))
    filings,counts=first_known_quarters(raw,history,bse,pd.bdate_range('2024-01-01','2024-06-01'),{'A','B'})
    assert set(filings.symbol)=={'A','B'}
    assert list(filings.revenue_inr)==[100,110]
    assert set(filings.available)=={pd.Timestamp('2024-01-08')}
    assert counts['bse_mapped_rows']==1
    assert counts['invalid_dates']==2
    signals=quarterly_signals(filings)
    assert signals.set_index('symbol').loc['A','quarter_profit_margin']==.15
    assert pd.isna(signals.set_index('symbol').loc['B','quarter_ebitda_margin'])
    with pytest.raises(ValueError,match='filing availability'):
        first_known_quarters(raw.drop(columns='report_date'),history,bse,pd.DatetimeIndex([]),{'A'})


def test_quarter_growth_uses_only_already_released_statements():
    filings=pd.DataFrame({'symbol':'A','basis':'consolidated',
                           'available':pd.to_datetime(['2024-05-02','2024-07-01','2024-10-01']),
                           'quarter_end':pd.to_datetime(['2024-03-31','2023-12-31','2024-06-30']),
                           'revenue_inr':[120,100,150],'net_profit_inr':[10,10,20],'ebitda_inr':[15,15,30]})
    t=quarterly_signals(filings).set_index('available')
    f='quarter_qoq_revenue_inr'
    assert pd.isna(t.loc[pd.Timestamp('2024-05-02'),f])
    assert t.loc[pd.Timestamp('2024-10-01'),f]==.25


def test_announcements_exclude_ambiguous_times_and_use_prior_identity():
    days=pd.bdate_range('2024-02-01','2024-02-08')
    events=pd.DataFrame({'isin':['X','X','X'],'category':['Financial Results']*3,
                         'dissemination_ts':pd.to_datetime(['2024-02-01 09:15','2024-02-02 08:00','2024-02-05 17:00'])})
    equity=pd.DataFrame({'date':days,'isin':'X','symbol':'A'})
    assert list(next_open_index(events.dissemination_ts,days+pd.Timedelta(hours=9,minutes=15)))==[1,1,3]
    t=announcement_features(events,equity,days).set_index('date')
    assert t.event_results_now.tolist()==[1,0,1,0,0]
    assert t.event_30d_total.tolist()==[1,1,2,2,2]
    assert t.event_days_since.tolist()==[0,3,0,1,2]


def test_shuffle_preserves_missing_and_all_within_day_values():
    d=pd.DataFrame({'date':pd.to_datetime(['2020-01-01']*5+['2020-01-02']*3),
                    'f':[1.,2.,3.,np.nan,4.,100.,110.,120.]})
    shuffled=shuffle_within_date(d,['f'])
    assert shuffled.f.isna().equals(d.f.isna())
    for _,group in d.groupby('date'):
        assert sorted(shuffled.loc[group.index,'f'].dropna())==sorted(group.f.dropna())
    assert not np.array_equal(shuffled.f.fillna(-1),d.f.fillna(-1))


def test_paired_block_interval_for_constant_and_empty_series():
    dates=pd.date_range('2020-01-01',periods=60)
    assert interval(pd.Series(.01,index=dates))==pytest.approx([.01,.01])
    assert interval(pd.Series(np.nan,index=dates))==[None,None]


def test_random_basket_uses_the_same_tickers_when_strategy_order_changes():
    from scripts.dataset_value.experiment import TARGET, basket_table

    date=pd.Timestamp('2020-01-01')
    frame=pd.DataFrame({'date':[date]*20, 'symbol':[f'T{i:02}' for i in range(20)],
                        TARGET:np.arange(20)/10, 'ascending':np.arange(20), 'descending':-np.arange(20)})
    benchmark=pd.Series([.01],index=[date])
    first=basket_table(frame,'ascending',{date},benchmark)['periods'][0]
    second=basket_table(frame,'descending',{date},benchmark)['periods'][0]
    assert first['top_return']!=second['top_return']
    assert first['random_top_return']==second['random_top_return']
    assert first['random_bottom_return']==second['random_bottom_return']


def test_coverage_switch_reads_research_artifact_only_when_requested():
    from pathlib import Path

    from scripts.feature_coverage import coverage

    root=Path(__file__).resolve().parents[1]
    assert 'research_coverage' not in coverage(root)
    report=coverage(root,include_research=True)
    assert 'research_coverage' in report
    if report['research_coverage'] is not None:
        assert 'quarterly_mapping' in report['research_coverage']


def test_style_exposures_ignore_same_session_closes(monkeypatch):
    from scripts.dataset_value.features import style_signals

    days=pd.bdate_range('2024-01-01',periods=68)
    clock=np.arange(len(days))
    market=pd.Series(100*np.cumprod(1+.004*np.sin(clock)),index=days)
    mid=pd.Series(100*np.cumprod(1+.007*np.cos(clock/2)),index=days)

    def index_prices(path):
        return pd.DataFrame({'Close':market.copy() if 'NIFTY_500' in str(path) else mid.copy()})

    monkeypatch.setattr(pd,'read_parquet',index_prices)
    close=pd.Series(20*np.cumprod(1+.003*np.sin(clock)+.001*np.cos(clock/3)))
    price=pd.DataFrame({'symbol':'A','date':days,'isin':'IN123','adj_close':close,'adj_factor_cumulative':1.})
    previous=style_signals(price,days)
    assert previous.iloc[-1].notna().all()
    price.loc[price.index[-1],'adj_close']*=1.7
    market.iloc[-1]*=1.12
    mid.iloc[-1]*=1.21
    pd.testing.assert_series_equal(style_signals(price,days).iloc[-1],previous.iloc[-1])
