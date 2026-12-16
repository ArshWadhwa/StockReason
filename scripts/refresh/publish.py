"""Publish only a verified after-close bundle and its append-only score partitions."""
import argparse
import fcntl
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from api.dashboard import DashboardStore
from scripts.dashboard.build_dashboard_data import build as build_dashboard, write as write_json
from scripts.dataset_value.experiment import HORIZON, REALIZED, TARGET, basket_table, measurement
from scripts.refresh.fidelity import MODEL, digest
from scripts.refresh.refresh_scores import TAPE, latest_score, write
from scripts.refresh.sources import market_paths
from scripts.refresh.rollover import NEXT
from scripts.refresh.hold import active_hold

POINTER='data/refresh/accepted/current.json'
PANEL='data/processed/canonical_panel.parquet'


def pointer_state(root):
    path=root/POINTER
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def switch_pointer(root, candidate, validator):
    """Verify all assets before replacing the single small serving pointer."""
    validator()
    pointer=root/POINTER
    temp=pointer.with_name('.current-'+uuid4().hex+'.json')
    try:
        write(temp,candidate)
        if active_hold(root):
            raise ValueError('Refresh publication is paused.')
        os.replace(temp,pointer)
    finally:
        temp.unlink(missing_ok=True)


def score_rows(frame, models, features, reference_schema):
    if frame.duplicated(['date','symbol']).any() or frame.empty:
        raise ValueError('New scored stock-dates must be unique and present.')
    result=frame[['date','symbol','liquid']].copy()
    for name in ('full','liquid'):
        expected=models[name]
        if expected.feature_name()!=features:
            raise ValueError('A saved ranker does not match its manifest feature order.')
        mask=frame.liquid if name=='liquid' else np.ones(len(frame),dtype=bool)
        result.loc[mask,'score_'+name]=expected.predict(frame.loc[mask,features],num_threads=4)
    if result.score_full.isna().any() or result.loc[result.liquid,'score_liquid'].isna().any():
        raise ValueError('A score is missing for an eligible name.')
    result[TARGET]=np.nan
    result[REALIZED]=pd.Series(pd.NaT,index=result.index,dtype='datetime64[ns]')
    result['execution_return']=np.nan
    return result[reference_schema.names].astype({'date':'datetime64[ns]','symbol':'str','liquid':'bool'})


def structural_windows(rows, actions):
    """Identify label windows whose economic endpoint needs separate evidence."""
    structural=actions.loc[actions.type.isin(['bonus','split','demerger','rights','merger']),['symbol','ex_date']].dropna()
    known={symbol:pd.DatetimeIndex(values.ex_date).sort_values() for symbol,values in structural.groupby('symbol')}
    coverage=pd.Series(False,index=rows.index)
    for symbol,dates in known.items():
        r=rows.loc[rows.symbol.eq(symbol)&rows[REALIZED].notna()]
        coverage.loc[r.index]=dates.searchsorted(r[REALIZED],side='right')>dates.searchsorted(r.date,side='right')
    return coverage


def newly_observable(candidates, realization, cutoff):
    schedule=candidates.assign(**{REALIZED:candidates.date.map(realization)})
    return schedule.loc[schedule[REALIZED].gt(pd.Timestamp(cutoff))].copy()


def label_ledger(root, all_scores, features, actions):
    panels=pd.read_parquet(root/PANEL,columns=['date','symbol','close',TARGET,REALIZED,'target_price_21d','is_nominal_target_valid_21d'])
    prices=pd.concat([panels[['date','symbol','close']],features[['date','symbol','close']]],ignore_index=True)
    prices['date']=prices.date.astype('datetime64[ns]')
    prices=prices.set_index(['date','symbol']).close
    if not prices.index.is_unique:
        raise ValueError('The nominal label source has duplicated stock-dates.')
    dates=pd.DatetimeIndex(prices.index.get_level_values('date').unique()).sort_values()
    realization=pd.Series(dates[HORIZON:],index=dates[:-HORIZON])
    recent=panels.date.isin(dates[dates.searchsorted(pd.Timestamp(latest_score(root,frozen=True)))-80:])&panels.is_nominal_target_valid_21d
    truth=panels.loc[recent,['date','symbol','close',TARGET,REALIZED,'target_price_21d']].copy()
    future=prices.reindex(pd.MultiIndex.from_arrays([truth.date.map(realization),truth.symbol])).to_numpy()
    nominal=future/truth.close-1.
    comparable=np.isfinite(nominal)
    if not comparable.any() or not truth.date.map(realization).eq(truth[REALIZED]).all() or not np.allclose(
        truth.target_price_21d/truth.close-1,truth[TARGET],rtol=1e-9,atol=1e-10
    ):
        raise ValueError('Saved nominal return construction was not reproduced.')
    explained=structural_windows(truth,actions)
    differences=comparable&~np.isclose(nominal,truth[TARGET],rtol=1e-9,atol=1e-10)
    if (differences&~explained).any():
        raise ValueError('A nominal endpoint mismatch has no documented corporate action.')
    candidates=all_scores.loc[all_scores[TARGET].isna(),['date','symbol']].copy()
    # Preserve historical nulls whose nominal horizons were already complete.
    candidates=newly_observable(candidates,realization,latest_score(root,frozen=True))
    base=prices.reindex(pd.MultiIndex.from_frame(candidates[['date','symbol']])).to_numpy()
    end=prices.reindex(pd.MultiIndex.from_arrays([candidates[REALIZED],candidates.symbol])).to_numpy()
    keep=np.isfinite(base)&np.isfinite(end)&(base>0)&(end>0)
    candidates[TARGET]=np.divide(end,base,out=np.full(len(base),np.nan),where=keep)-1
    withheld=keep&structural_windows(candidates,actions)
    ledger=candidates.loc[keep&~withheld].copy()
    return ledger,dates,{'label_validation_rows':len(truth),'label_validation_comparable_price_pairs':int(comparable.sum()),
                          'label_validation_exact_price_pairs':int((comparable&~differences).sum()),
                          'historical_structural_endpoint_mismatches':int(differences.sum()),
                          'historical_labels_without_two_observed_closes':int((~comparable).sum()),
                          'new_labels_withheld_for_structural_actions':int(withheld.sum()),'rows_matured':len(ledger),
                          'dates_matured':int(ledger.date.nunique()),
                          'end':str(all_scores.loc[all_scores[TARGET].notna(),'date'].max().date())}


def updated_tape(combined, ledger):
    merged=combined.merge(ledger,on=['date','symbol'],how='left',suffixes=('_old','_new'),validate='one_to_one')
    for label in (TARGET,REALIZED):
        merged[label]=merged.pop(label+'_old').combine_first(merged.pop(label+'_new'))
    return merged[combined.columns]


def save_evidence(root,tape,dates,nifty,accepted):
    start=dates.searchsorted(pd.Timestamp('2020-01-01'))
    rebalances=set(dates[start:-(HORIZON+1):HORIZON])
    close=nifty.Close.reindex(dates)
    benchmark=close.shift(-HORIZON)/close-1
    saved=json.loads((root/'results/dataset_experiments/baseline.json').read_text())
    if dates.max().year == 2027:
        current = json.loads((root / NEXT / 'manifest.json').read_text())
        for name, entry in current['records'].items():
            saved[name]['2027'] = {'trees': entry['trees']}
    baseline={}
    baskets={}
    for policy in ('complete','observed'):
        baskets[policy]={'model_id':'T1 Rank + New Features','schedule':'Every 21st observed session from the first 2020 bar',
                         'random_baseline':{'seed':42,'method':'Equal weighted disjoint deciles in ticker order, seed 42 plus date ordinal.'}}
    for cohort in ('full','liquid'):
        observations=tape if cohort=='full' else tape.loc[tape.liquid]
        score='score_'+cohort
        daily=measurement(observations,score,rebalances)
        baseline[cohort]={str(year):{'trees':saved[cohort][str(year)]['trees'],**r.to_dict()}
                          for year,r in daily.groupby(daily.index.year).mean().iterrows()}
        baseline[cohort]['overall']=daily.mean().to_dict()
        for policy in ('complete','observed'):
            table=basket_table(observations,score,rebalances,benchmark,complete=policy=='complete')
            baskets[policy]['return_type']=table['return_type']
            baskets[policy][cohort]={'status':'available',**table}
    directory=accepted/'evidence'
    directory.mkdir()
    write_json(directory/'baseline.json',baseline)
    for policy,table in baskets.items():
        write_json(directory/f'{policy}.json',table)
    return directory


def verify_dashboard(root, work, frame, scores, tape, meta):
    bundle=DashboardStore(work,root)
    manifest=bundle.verified(force=True)
    latest=frame.date.max()
    if manifest['as_of']!=str(latest.date()):
        raise ValueError('Dashboard as-of and verified score date disagree.')
    actual=bundle.payload('rankings_latest.json')['cohorts']
    raw=pd.read_parquet(root/meta['adjusted_prices'],columns=['date','series','symbol','name','close','turnover'])
    raw=raw.loc[pd.to_datetime(raw.date).eq(latest)&raw.series.eq('EQ')].set_index('symbol')
    for cohort in ('full','liquid'):
        field='score_'+cohort
        expected=scores.loc[scores.date.eq(latest)&scores[field].notna()].sort_values([field,'symbol'],ascending=[False,True])
        actual_frame=pd.DataFrame(actual[cohort]).set_index('symbol')
        rows=actual_frame.index
        if rows.tolist()!=expected.symbol.tolist() or not np.array_equal(actual_frame['rank'],np.arange(1,len(rows)+1)):
            raise ValueError('Dashboard ranks differ from frozen T1 scores.')
        np.testing.assert_array_equal(actual_frame['close'],raw.loc[rows,'close'])
        np.testing.assert_array_equal(actual_frame['name'],raw.loc[rows,'name'])
        np.testing.assert_allclose(actual_frame['turnover_value'],raw.loc[rows,'turnover'],atol=0,rtol=0)
        source=frame.loc[frame.date.eq(latest)].set_index('symbol')
        for key in ('ret_21d','ret_63d','vol_20d','vol_60d','delivery_pct','promoter_pct','fii_pct'):
            np.testing.assert_allclose(actual_frame[key].astype(float),source.loc[rows,key].astype(float),rtol=0,atol=0,equal_nan=True)
    extra=bundle.payload('evidence.json')['maturity']
    if extra['rows_matured']!=meta['maturity']['rows_matured'] or pd.Timestamp(extra['end'])!=tape.loc[tape[TARGET].notna(),'date'].max():
        raise ValueError('Dashboard maturity disclosure differs from the outcome tape.')
    return manifest


def score_folds(root, frames, schema):
    parts = []
    for year, subset in frames.groupby(frames.date.dt.year, sort=True):
        if year not in (2026, 2027):
            raise ValueError('No verified T1 model for this year.')
        folder = root / (MODEL if year == 2026 else NEXT)
        manifest = json.loads((folder / 'manifest.json').read_text())
        if manifest['fold_year'] != year or set(manifest['records']) != {'full', 'liquid'}:
            raise ValueError('Invalid fold manifest.')
        models = {}
        for cohort, entry in manifest['records'].items():
            if year == 2027 and (entry['replay_max_difference'] != 0 or entry['replay_rows'] <= 0
                    or entry['last_fit_realization'] >= manifest['replay_dates'][0]
                    or entry['last_fit_date'] >= manifest['embargo_starts']):
                raise ValueError('Annual replay gate failed.')
            path = folder / (cohort + '.txt')
            if digest(path) != entry['sha256']:
                raise ValueError('The verified T1 model bytes changed.')
            models[cohort] = lgb.Booster(model_file=str(path))
        parts.append(score_rows(subset, models, manifest['feature_order'], schema))
    return pd.concat(parts, ignore_index=True), folder


def _publish(root,stage,validation,feature_path,feature_report,repair_evidence=False):
    src=json.loads((stage/'provenance.json').read_text())
    old=pointer_state(root)
    if repair_evidence and (not old or old['staging_run']!=stage.name):
        raise ValueError('Evidence correction requires the same already published staging run.')
    if old and old['staging_run']==stage.name and not repair_evidence:
        return {'status':'no_new_session','rankings_as_of':old['as_of'],'added_sessions':0}
    verified=json.loads(validation.read_text())
    causal=json.loads(feature_report.read_text())
    if verified['staging_run']!=stage.name or causal['status']!='verified' or verified['global_blocks']:
        raise ValueError('Source and feature gates must pass before publishing.')
    if len(causal['lookahead'])<min(10,len(verified['acceptable_prefix'])):
        raise ValueError('The ten-date historical cutoff gate is incomplete.')
    if causal.get('feature_sha256')!=digest(feature_path):
        raise ValueError('The feature tape is missing its verified checksum.')
    frames=pd.read_parquet(feature_path)
    dates=sorted(frames.date.dt.strftime('%Y-%m-%d').unique())
    if dates!=verified['acceptable_prefix'] or dates[-1]!=src['status']['trading_date']:
        raise ValueError('The feature tape must contain exactly the fully validated revision dates.')
    for name,source in src['files'].items():
        if digest(stage/name)!=source['sha256']:
            raise ValueError('Staged bytes changed after validation.')
    base = pd.read_parquet(root / TAPE)
    scores, m = score_folds(root, frames, pq.ParquetFile(root/TAPE).schema_arrow)
    as_of=dates[-1]
    previous=old['as_of'] if old else str(latest_score(root,frozen=True))
    if as_of<=previous and not repair_evidence:
        return {'status':'no_new_session','rankings_as_of':previous,'added_sessions':0}
    if old:
        prior=pd.read_parquet(root/old['tape'])
        cols=['date','symbol','score_full','score_liquid','liquid']
        full_prior=prior.loc[prior.date.gt(pd.Timestamp(latest_score(root,frozen=True))),cols].sort_values(['date','symbol']).reset_index(drop=True)
        reproduced=scores.loc[scores.date.le(pd.Timestamp(previous)),cols].sort_values(['date','symbol']).reset_index(drop=True)
        pd.testing.assert_frame_equal(full_prior,reproduced,check_dtype=False,check_exact=True)
    started=datetime.now(UTC)
    run_id=started.strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
    accepted=root/'data/refresh/accepted'/run_id
    score_dir=root/'results/live_scores'/run_id
    combined=pd.concat([base,scores],ignore_index=True)
    years = sorted(frames.date.dt.year.unique())
    actions = pd.concat([pd.read_parquet(stage / market_paths(year)[3]) for year in years], ignore_index=True)
    ledger,calendar,maturity=label_ledger(root,combined,frames,actions)
    final=updated_tape(combined,ledger)
    maturity['end']=str(final.loc[final[TARGET].notna(),'date'].max().date())
    maturity['last_realized_session']=str(final[REALIZED].dropna().max().date())
    if old and not repair_evidence:
        before=pd.read_parquet(root/old['tape'],columns=['date','symbol',TARGET])
        old_observed=pd.MultiIndex.from_frame(before.loc[before[TARGET].notna(),['date','symbol']])
        newly_matured=ledger.loc[~pd.MultiIndex.from_frame(ledger[['date','symbol']]).isin(old_observed)]
        maturity['rows_matured']=len(newly_matured)
        maturity['dates_matured']=int(newly_matured.date.nunique())
    accepted.mkdir(parents=True,exist_ok=False)
    score_dir.mkdir(parents=True,exist_ok=False)
    partitions=[]
    if repair_evidence:
        partitions=[root/name for name in old['supporting_sources'] if name.endswith('/part.parquet')]
    for day,group in scores.loc[scores.date.gt(pd.Timestamp(previous))].groupby('date'):
        path=score_dir/f'date={day.date()}'/'part.parquet'
        path.parent.mkdir()
        group.to_parquet(path,index=False)
        partitions.append(path)
    ledger.to_parquet(score_dir/'outcomes.parquet',index=False)
    final.to_parquet(score_dir/'combined.parquet',index=False)
    sources=accepted/'sources'
    shutil.copytree(stage,sources,ignore=shutil.ignore_patterns('audit'))
    ev=save_evidence(root,final,calendar,pd.read_parquet(sources/'indices/NIFTY_50.parquet'),accepted)
    relative=lambda p:str(p.resolve().relative_to(root.resolve()))
    meta={'run_id':run_id,'staging_run':stage.name,'revision':src['revision'],'as_of':as_of,
          'upstream_completed_session':src['status']['trading_date'],'calendar_sessions':dates,
          'last_successful_refresh':started.isoformat(),'new_sessions':[d for d in dates if d>previous],
          'evidence_correction':repair_evidence,
          'model_manifest':relative(m/'manifest.json'),'research_end':str(latest_score(root,frozen=True)),
          'tape':relative(score_dir/'combined.parquet'),'features':relative(feature_path),
          'adjusted_prices':relative(sources/market_paths(pd.Timestamp(as_of).year)[1]),
          'adjusted_partitions':[relative(sources/market_paths(year)[1]) for year in years],
          'baseline':relative(ev/'baseline.json'),'basket_observed':relative(ev/'observed.json'),
          'basket_complete':relative(ev/'complete.json'),'maturity':maturity,
          'older_adjustment_multipliers':{key:float(np.prod([step[1] for step in val]))
                                         for key,val in causal['corporate_action_factors'].items()},
          'supporting_sources':[relative(p) for p in (sources/'provenance.json',validation,feature_report,
               score_dir/'outcomes.parquet',*partitions)],'daily':causal['daily']}
    bundle=accepted/'dashboard'
    build_dashboard(root,bundle,refresh=meta)
    candidate={**meta,'bundle':relative(bundle)}
    switch_pointer(root,candidate,lambda:verify_dashboard(root,bundle,frames,scores,final,meta))
    report={'status':'published','added_sessions':len(meta['new_sessions']),'rankings_as_of':as_of,**candidate}
    write(root/'logs/refresh'/f'{run_id}-published.json',report)
    return report


def publish(root,stage,validation,feature_path,feature_report,repair_evidence=False):
    lock_path=root/'logs/refresh/.cache/publish.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _publish(root,stage,validation,feature_path,feature_report,repair_evidence)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('stage','validation','features','feature_report'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--repair-evidence',action='store_true',help='Rebuild the served evidence without appending duplicate scores.')
    args=parser.parse_args()
    print(json.dumps(publish(ROOT,args.stage,args.validation,args.features,args.feature_report,args.repair_evidence),indent=2))
