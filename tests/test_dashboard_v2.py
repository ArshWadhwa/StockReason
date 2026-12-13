"""Parity and failure behavior for the saved StockReason v2 data contract."""
from datetime import date, datetime
from pathlib import Path
import json
import re
from zoneinfo import ZoneInfo

import duckdb
from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.dashboard import DashboardStore, FILES, age_status, digest, router
from api.dashboard_policy import FORBIDDEN
from scripts.dashboard.build_dashboard_data import (
    ROOT, EXP, LEGACY, NEWS, PANEL, PILOT_PRICES, REGISTRY, SENTIMENT,
    SNAP, TAPE, WALK, build,
)

OUT = ROOT/'data/derived/dashboard'
TARGET='target_return_nominal_21d'


def read(path):
    return json.loads((ROOT/path).read_text())


def make_client(store):
    app=FastAPI()
    app.state.dashboard_store=store
    app.include_router(router)
    return TestClient(app)


@pytest.fixture(scope='module')
def client():
    assert (OUT/'manifest.json').is_file(), 'Build the local dashboard data before running parity tests'
    return make_client(DashboardStore())


def body(client, endpoint):
    response=client.get('/api/v2/'+endpoint)
    assert response.status_code==200, response.text
    result=response.json()
    assert result['status']=='available'
    assert result['as_of'] and result['source'] and result['definition']
    assert not FORBIDDEN.search(response.text)
    return result['data']


@pytest.fixture(scope='module')
def query():
    with duckdb.connect(config={'threads':2,'memory_limit':'1500MB'}) as db:
        yield db


def test_meta_lineage_counts_source_hash_and_freshness(client,query):
    meta=body(client,'meta')
    day,base,liq=query.execute(f"""
      select cast(date as varchar),count(*),count(score_liquid) from read_parquet(?) group by date order by date desc limit 1
    """,[str(ROOT/TAPE)]).fetchall()[0]
    assert meta['sources'][0]['as_of']==day[:10]
    assert [meta['counts'][key] for key in ('full','liquid')]==[base,liq]
    source=body(client,'source?path='+TAPE)
    assert source['sha256']==digest(ROOT/TAPE)
    assert source['rows']==query.execute('select count(*) from read_parquet(?)',[str(ROOT/TAPE)]).fetchall()[0][0]
    assert meta['manifest_hash']==digest(OUT/'manifest.json')
    assert meta['sources'][0]['age']==(datetime.now(ZoneInfo('Asia/Kolkata')).date()-date.fromisoformat(day[:10])).days
    sessions=pd.DatetimeIndex(query.execute('select distinct date from read_parquet(?) order by date',[str(ROOT/PANEL)]).df().date)
    start=pd.Timestamp(meta['lineage']['year'],1,1)
    embargo=sessions[sessions.searchsorted(start)-21]
    assert meta['lineage']['embargo_starts']==embargo.strftime('%Y-%m-%d')
    assert pd.Timestamp(meta['lineage']['last_fit_observation']) in sessions[::10]
    assert pd.Timestamp(meta['lineage']['last_fit_observation'])<embargo


@pytest.mark.parametrize('cohort',['full','liquid'])
def test_every_rank_and_snapshot_value_matches_saved_inputs(client,query,cohort):
    result=body(client,'rankings?cohort='+cohort)
    api=pd.DataFrame(result['rows']).set_index('symbol')
    saved=query.execute(f"""
      with dates as (select distinct date from read_parquet(?) order by date desc limit 22),
      rows as (select date,symbol,liquid,row_number() over(partition by date order by score_{cohort} desc,symbol) r,
                      count(*) over(partition by date) n
               from read_parquet(?) where score_{cohort} is not null and date in
               ((select max(date) from dates),(select min(date) from dates)))
      select a.*, b.r prior from rows a left join rows b on a.symbol=b.symbol and b.date=(select min(date) from dates)
      where a.date=(select max(date) from dates) order by a.r
    """,[str(ROOT/TAPE),str(ROOT/TAPE)]).df().set_index('symbol')
    assert api.index.tolist()==saved.index.tolist()
    np.testing.assert_array_equal(api['rank'],saved.r)
    np.testing.assert_array_equal(api['liquid'],saved.liquid)
    np.testing.assert_allclose(api.percentile,(saved.n-saved.r+1)/saved.n*100,atol=1e-12)
    np.testing.assert_array_equal(api.quintile,5-((saved.r-1)*5//saved.n))
    np.testing.assert_allclose(api.prior_rank,saved.prior,equal_nan=True)
    np.testing.assert_allclose(api.rank_change,saved.prior-saved.r,equal_nan=True)
    fields=['ret_21d','ret_63d','vol_20d','vol_60d','delivery_pct','promoter_pct','fii_pct']
    snapshot=pd.read_parquet(ROOT/SNAP).set_index('symbol').reindex(api.index)
    for field in fields:
        np.testing.assert_allclose(api[field],snapshot[field],equal_nan=True)
        expected=100*snapshot[field].rank(method='average')/snapshot[field].count()
        np.testing.assert_allclose(api[field+'_percentile'],expected,rtol=0,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(api.turnover_percentile,snapshot.cross_sec_turnover_pctile*100,equal_nan=True)
    vendor=ROOT/f'data/indian-markets/prices_adjusted/nse_{saved.date.iloc[0].year}.parquet'
    quotes=query.execute("""
        select v.symbol,v.name,v.close,v.turnover from read_parquet(?) v
        join read_parquet(?) p on v.date=p.date and v.symbol=p.symbol and v.series=p.series
        where p.date=? qualify count(*) over(partition by v.symbol)=1
    """,[str(vendor),str(ROOT/PANEL),saved.date.iloc[0].to_pydatetime()]).df().set_index('symbol').reindex(api.index)
    np.testing.assert_allclose(api.close,quotes.close,equal_nan=True)
    np.testing.assert_allclose(api.turnover_value,quotes.turnover,equal_nan=True)
    assert api.name.fillna('').tolist()==quotes.name.fillna('').tolist()


def test_evidence_metrics_baskets_and_model_comparison_are_exact(client):
    result=body(client,'evidence')
    assert result['baseline']==read(EXP+'baseline.json')
    walker=read(WALK)['overall']
    replay=read(LEGACY)['F8_direct_log']['2024–2026']
    for row in result['comparison']:
        cohort=row['cohort']
        key=row['model']
        fitted=(key+(' [liquid]' if cohort=='liquid' else ' [full]'))
        expected=walker.get(fitted,walker.get(key,replay))
        assert [row[k] for k in ('ic','nonoverlap_ic','spread')]==[expected.get(k) for k in ('ic','nonoverlap_ic','spread')]
    for policy,filename in [('complete','basket_win_rate.json'),('observed','basket_win_rate_observed.json')]:
        source=read(EXP+filename)
        for c in ('full','liquid'):
            for k in ('strategy','random_equal_weight'):
                assert result['baskets'][policy]['cohorts'][c][k]==source[c][k]


@pytest.mark.parametrize(('cohort','bins'),[('full',5),('liquid',5),('full',10),('liquid',10)])
def test_bucket_chart_uses_equal_weighted_session_means(client,query,cohort,bins):
    output=body(client,'evidence')['bins'][cohort][str(bins)]
    rows=query.execute(f"""
      with cross_section as (
        select date, {TARGET} as outcome, row_number() over(partition by date order by score_{cohort} desc,symbol) seq,
               count(*) over(partition by date) names from read_parquet(?) where score_{cohort} is not null
      ), daily as (
        select date,{bins}-cast(floor((seq-1)*{bins}.0/names) as int) bucket,avg(outcome) mean_return
        from cross_section group by date,bucket
      )
      select bucket,avg(mean_return),count(mean_return) from daily group by bucket order by bucket
    """,[str(ROOT/TAPE)]).fetchall()
    for row,expected in zip(output['bins'],rows,strict=True):
        assert row['bin']==expected[0]
        assert row['mean']==pytest.approx(expected[1],abs=1e-12)
        assert row['sessions']==expected[2]
    assert output['spread']==pytest.approx(rows[-1][1]-rows[0][1],abs=1e-12)


def test_stock_history_and_pilot_parity(client,query):
    ranks=body(client,'rankings')['rows']
    pilot=pd.read_parquet(ROOT/SENTIMENT).sort_values('date')
    pick=next(r for r in ranks if r['symbol'] in set(pilot.ticker.str.removesuffix('.NS')))
    symbol=pick['symbol']
    stock=body(client,'stocks/'+symbol)
    assert stock['ranked']==pick
    assert stock['prices'] and stock['history']
    end=stock['prices'][-1]
    path=ROOT/f'data/indian-markets/prices_adjusted/nse_{end["date"][:4]}.parquet'
    values=query.execute('select adj_close from read_parquet(?) where date=? and symbol=?',
                         [str(path),end['date'],symbol]).fetchall()
    assert (end['close'],) in values
    rank=stock['history'][-1]
    assert (rank['date'],rank['rank'],rank['percentile'])==(pick['date'],pick['rank'],pick['percentile'])
    archived=stock['pilot']
    assert archived['news_end']==pd.read_parquet(ROOT/NEWS).query('ticker == @ticker',local_dict={'ticker':symbol+'.NS'}).date.max()
    tone=pilot.loc[pilot.ticker.eq(symbol+'.NS')].iloc[-1]
    assert archived['sentiment_end']==tone.date.strftime('%Y-%m-%d')
    assert archived['sentiment'][-1]['sentiment_mean']==pytest.approx(tone.sentiment_mean)
    other=next(r for r in ranks if r['symbol'] not in set(pilot.ticker.str.removesuffix('.NS')))
    assert body(client,'stocks/'+other['symbol'])['pilot'] is None


@pytest.mark.parametrize('cohort',['full','liquid'])
def test_volatility_bands_and_pilot_reference_dates(client,cohort):
    result=body(client,'risk?cohort='+cohort)
    snapshot=body(client,'rankings?cohort='+cohort)
    rows=sorted((r for r in snapshot['rows'] if r['vol_20d'] is not None),key=lambda r:(r['vol_20d'],r['symbol']))
    assert result['values']==[r['vol_20d'] for r in rows]
    assert result['bands']['calm']==sum(r['vol_20d_percentile']<=25 for r in rows)
    assert result['bands']['high']==sum(r['vol_20d_percentile']>75 for r in rows)
    assert sum(result['bands'].values())==len(snapshot['rows'])
    assert [r['symbol'] for r in result['highest']]==[r['symbol'] for r in reversed(rows[-8:])]
    hist=pd.read_parquet(ROOT/PILOT_PRICES,columns=['ticker','date']).groupby('ticker').date.max()
    assert len(result['intervals'])==len(hist)
    for interval in result['intervals']:
        assert interval['as_of']==hist.loc[interval['symbol']+'.NS'].strftime('%Y-%m-%d')
        assert interval['horizon']==21
        assert interval['lower']<interval['upper']


def test_pilot_interval_uses_the_existing_local_module(client):
    from api.data_hub import StockReasonDataHub

    pilot=body(client,'risk')['intervals'][0]
    source=StockReasonDataHub().get_stock_risk_profile(pilot['symbol'],as_of=pilot['as_of'])
    ref=next(i for i in source['conformal_intervals'] if i['coverage_label']=='80%')
    assert (pilot['lower'],pilot['upper'],pilot['observed_coverage'])==(ref['return_lower'],ref['return_upper'],ref['empirical_coverage'])


def test_limits_claims_match_archive_and_audit(client):
    result=body(client,'limits')
    registry=read(REGISTRY)
    assert result['registry']['registered']==len(registry['features'])
    for family in result['registry']['families']:
        assert family['registered']==len(registry['families'][family['name']]['features'])
        assert family['physical']==sum(f['coverage'] is not None for f in family['fields'])
        assert family['populated']==sum(bool(f['coverage']) for f in family['fields'])
    assert [result['audit'][k] for k in ('fixed','partial')]==[int(n) for n in re.search(r'(\d+) fixed, (\d+) partial',(ROOT/'FIX_REPORT.md').read_text()).groups()]
    assert len(result['verdicts'])==sum(bool(re.match(r'^\| [A-I]\. ',line)) for line in (ROOT/'DATASET_VALUE_REPORT.md').read_text().splitlines())
    assert result['unsuccessful']['calibration_skill']==read(WALK)['overall']['Calibrated Top/Bottom 20% [full]']['bss']


def test_unknown_stock_and_provenance_are_404(client):
    for route in ('stocks/UNKNOWN_EXAMPLE_SYMBOL','source?path=../.env'):
        r=client.get('/api/v2/'+route)
        assert r.status_code==404
        assert r.json()['status']=='unavailable'
        assert {'as_of','source','definition'} <= r.json().keys()


@pytest.mark.parametrize('empty',[False,True])
def test_missing_and_zero_row_builds_fail_closed(tmp_path,empty):
    if empty:
        (tmp_path/TAPE).parent.mkdir(parents=True)
        pd.DataFrame({'date':pd.Series(dtype='datetime64[ns]'),'symbol':pd.Series(dtype='str')}).to_parquet(tmp_path/TAPE)
    out=tmp_path/'out'
    assert build(tmp_path,out)['status']=='unavailable'
    test_client=make_client(DashboardStore(out,tmp_path))
    for name in ('meta','rankings','stocks/X','evidence','risk','limits'):
        response=test_client.get('/api/v2/'+name)
        assert response.status_code==503
        assert response.json()['as_of'] is None
        assert 'data' not in response.json()


def test_cached_bundle_fails_closed_when_artifact_or_upstream_changes(tmp_path):
    out=tmp_path/'bundle'
    out.mkdir()
    upstream=tmp_path/'source.json'
    upstream.write_text('{}')
    for name in FILES:
        (out/name).write_text('{}')
    original={'version':2,'status':'available','as_of':'2026-11-23','sources':{'source.json':{'sha256':digest(upstream)}},
              'artifacts':{name:{'rows':1,'sha256':digest(out/name)} for name in FILES}}
    (out/'manifest.json').write_text(json.dumps(original))
    store=DashboardStore(out,tmp_path)
    assert store.payload('rankings_latest.json')=={}
    file=out/'rankings_latest.json'
    file.write_text('{"changed":true}')
    test_client=make_client(store)
    assert 'checksum' in test_client.get('/api/v2/rankings').json()['reason']
    file.write_text('{}')
    assert store.payload('rankings_latest.json')=={}
    upstream.write_text('{"changed":true}')
    assert 'checksum' in test_client.get('/api/v2/rankings').json()['reason']


def test_frontend_has_no_restricted_copy_or_literal_tickers(client):
    symbols={r['symbol'] for r in body(client,'rankings')['rows']}
    active=ROOT/'frontend/src/dashboard'
    for file in active.glob('*.ts*'):
        text=file.read_text().replace('aria-live','aria-observation')
        assert not FORBIDDEN.search(text), file.name
        candidate_tokens=set(re.findall(r"""['"]([A-Z0-9&._-]{3,32})['"]""",text))
        assert not (candidate_tokens & symbols), file.name
        assert 'Math.random(' not in text


def test_status_thresholds_are_calendar_days():
    stamps=[age_status('2026-11-23',date(2026,11,d))['status'] for d in (22,26,27,30)]
    assert stamps==['unavailable','fresh','aging','aging']
    assert age_status('2026-11-23',date(2026,12,4))['status']=='stale'


def test_sparklines_returns_trailing_verified_closes(client):
    sample=[r['symbol'] for r in body(client,'rankings')['rows'][:2]]
    res=client.get(f"/api/v2/sparklines?symbols={','.join(sample)}&points=21")
    assert res.status_code==200
    payload=res.json()
    assert payload['status']=='available'
    sp=payload['data']['sparklines']
    assert set(sp.keys())==set(sample)
    for sym in sample:
        stock_prices=body(client,f'stocks/{sym}')['prices']
        expected=[round(float(p['close']),4) for p in stock_prices[-21:]]
        assert sp[sym]['closes']==expected
        assert sp[sym]['end_close']==expected[-1]
