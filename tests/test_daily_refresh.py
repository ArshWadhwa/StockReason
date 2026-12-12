"""Offline tests for upstream gating and staged-data validation."""
from datetime import date
import json

import numpy as np
import pandas as pd
import pytest

from scripts.refresh import refresh_scores as refresh
from scripts.refresh.parity import feature_stats
from scripts.refresh.sources import Redirects, SourceError, market_paths
from scripts.refresh.validation import adjusted_overlap, exact_overlap, index_validation, session_checks


class StubSource:
    def __init__(self, day):
        self.day=day
        self.downloads=0

    def discover(self):
        return {'date':self.day,'revision':'a'*40,'commit_time':'2026-12-12T08:09:35Z',
                'status':{'trading_date':str(self.day)},'files':{}}

    def stage(self, *args):
        self.downloads+=1
        raise AssertionError('A stale or metadata-only check must not stage files.')


@pytest.mark.parametrize('upstream',[date(2026,11,20),date(2026,11,23)])
def test_weekend_holiday_and_stale_source_are_noop(tmp_path,monkeypatch,upstream):
    monkeypatch.setattr(refresh,'latest_score',lambda _:date(2026,11,23))
    source=StubSource(upstream)
    first=refresh.run(tmp_path,source,download=True)
    second=refresh.run(tmp_path,source,download=True)
    assert first['status']==second['status']=='no_new_session'
    assert first['added_sessions']==second['added_sessions']==0
    assert source.downloads==0 and not (tmp_path/'data').exists()
    assert len(list((tmp_path/'logs/refresh').glob('*.json')))==2


def test_new_session_metadata_mode_does_not_download(tmp_path,monkeypatch):
    monkeypatch.setattr(refresh,'latest_score',lambda _:date(2026,11,23))
    report=refresh.run(tmp_path,StubSource(date(2026,12,11)))
    assert report['status']=='new_session_available'
    assert not (tmp_path/'data').exists()


def equity_fixture():
    rows=[]
    for d in pd.bdate_range('2026-11-04',periods=8):
        rows.append({'date':d,'symbol':'X','series':'EQ','open':10.,'high':12.,'low':9.,'close':11.,
                     'adj_close':11.,'volume':15})
    return pd.DataFrame(rows)


def test_raw_overlap_preserves_history_and_reports_adjustment_difference():
    original=equity_fixture()
    revised=original.copy()
    revised.loc[0,'adj_close']=5.5
    cutoff=original.date.max()
    assert exact_overlap(original,revised,cutoff,['close','volume'])['changed_rows']==0
    changes=adjusted_overlap(original,revised,cutoff)
    assert len(changes)==1 and changes.relative_change.iloc[0]==-.5
    revised.loc[3,'volume']=70
    overlap=exact_overlap(original,revised,cutoff,['close','volume'])
    assert overlap['changed_rows']==1 and overlap['changed_by_field']['volume']==1


def test_corrupt_session_blocks_every_following_session():
    raw=equity_fixture()
    index=set(raw.date)
    cutoff,upstream=raw.date.iloc[4],raw.date.iloc[-1]
    adjusted=raw.copy()
    delivery=raw.copy()
    delivery.loc[6,'volume']=99
    rows,_=session_checks(raw,adjusted,delivery,index,cutoff,upstream,{'NIFTY':index,'VIX':index})
    assert [x['status'] for x in rows]==['session_inputs_match','rejected','rejected']
    assert rows[1]['delivery_volume_mismatches']==1
    assert 'An earlier session failed validation.' in rows[2]['reasons']


def test_missing_index_date_cannot_be_filled_from_an_older_close():
    raw=equity_fixture()
    index=set(raw.date)
    cutoff,upstream=raw.date.iloc[4],raw.date.iloc[-1]
    rows,_=session_checks(raw,raw,raw,index,cutoff,upstream,{'NIFTY':index,'VIX':index-{raw.date.iloc[5]}})
    assert all(r['status']=='rejected' for r in rows)
    assert rows[0]['reasons']==['Missing exact-session VIX']


def test_index_overlap_detects_a_changed_close(tmp_path):
    dates=pd.bdate_range('2026-01-01',periods=65,name='Date')
    a=pd.DataFrame({'Close':np.full(65,100.)},index=dates)
    old,new=tmp_path/'old.parquet',tmp_path/'new.parquet'
    a.iloc[:60].to_parquet(old)
    a.to_parquet(new)
    ok,sessions=index_validation(old,new)
    assert ok['ok'] and ok['overlap_dates']==60
    assert dates[-1] in sessions
    a.iloc[42,0]=101.
    a.to_parquet(new)
    result,_=index_validation(old,new)
    assert not result['ok'] and result['different_cells']==1


def test_feature_parity_counts_divergent_nulls_as_failures():
    left=pd.DataFrame({'x':[0.0,2.0,np.nan,10.0,np.nan]})
    right=pd.DataFrame({'x':[0.0,2.000001,np.nan,np.nan,7.0]})
    result=feature_stats(left,right,['x'])['x']
    assert result['numeric_pairs']==2
    assert result['one_missing']==2
    assert result['both_missing']==1
    assert result['fraction_within_tolerance']==.5


def test_changed_stage_is_rejected_before_any_consumer_can_open_it(tmp_path):
    run='20261212T134438Z-69a8de54'
    stage=tmp_path/'data/refresh/staging'/run
    stage.mkdir(parents=True)
    staged=stage/'contained.parquet'
    staged.write_text('changed stage bytes')
    (stage/'provenance.json').write_text(json.dumps({'status':{'trading_date':'2026-12-11'},
                                                    'files':{'contained.parquet':{'sha256':'a'*64}}}))
    old=tmp_path/'data/derived/dashboard/manifest.json'
    old.parent.mkdir(parents=True)
    old.write_text('previous snapshot')
    with pytest.raises(ValueError,match='Staged checksum mismatch'):
        refresh.validate(tmp_path,run)
    assert old.read_text()=='previous snapshot'


def test_only_yearly_required_paths_and_no_external_redirect():
    files=market_paths(2026)
    assert len(files)==5 and all('bse' not in name for name in files)
    assert all('metrics' not in name and 'universe' not in name for name in files)
    with pytest.raises(SourceError,match='outside'):
        Redirects(True).redirect_request(None,None,302,'Moved',{},'https://example.com/?signed=1')
    with pytest.raises(SourceError,match='outside'):
        Redirects(False).redirect_request(None,None,302,'Moved',{},'https://us.aws.cdn.hf.co/?signed=1')
