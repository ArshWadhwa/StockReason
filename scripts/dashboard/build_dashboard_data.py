"""Build the StockReason v2 bundle from saved local research artifacts."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from api.dashboard_policy import FORBIDDEN
from scripts.feature_coverage import coverage

EXP = 'results/dataset_experiments/'
WALK = 'results/ranking_upgrade/ranking_walk_forward.json'
LEGACY = 'results/ranking_upgrade/legacy_replay.json'
TAPE = EXP + 'baseline_scores.parquet'
SNAP = 'models/features_latest.parquet'
PANEL = 'data/processed/canonical_panel.parquet'
PILOT_PRICES = 'data/processed/price_features.parquet'
RAW_PILOT = 'data/raw/prices/all_stocks_raw.parquet'
NEWS = 'data/raw/news/headlines.parquet'
SENTIMENT = 'data/processed/sentiment_features.parquet'
REGISTRY = 'feature_registry.json'
TARGET = 'target_return_nominal_21d'
MODEL = 'T1 Rank + New Features'
PROFILE = ('ret_21d','ret_63d','vol_20d','vol_60d','delivery_pct','promoter_pct','fii_pct')
COHORTS = ('full','liquid')
HORIZON = 21
BANDS = (25, 75)
STUDY = EXP + 'early_selection.json'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(root, name):
    return json.loads((root/name).read_text())


def clean(value):
    if isinstance(value,dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [clean(v) for v in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value,(float,np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    if isinstance(value,np.bool_):
        return bool(value)
    if isinstance(value,pd.Timestamp):
        return value.strftime('%Y-%m-%d')
    return value


def write(path, obj):
    path.write_text(json.dumps(clean(obj), allow_nan=False, ensure_ascii=False, separators=(',',':'))+'\n')


def publish_unavailable(output, manifest):
    with TemporaryDirectory(dir=output) as scratch:
        temporary=Path(scratch)/'manifest.json'
        write(temporary,manifest)
        temporary.replace(output/'manifest.json')


def iso(value):
    return pd.Timestamp(value).date().isoformat() if pd.notna(value) else None


def ranked(tape, cohort):
    score=f'score_{cohort}'
    df=tape.loc[tape[score].notna(),['date','symbol','liquid',TARGET,score]].copy()
    if cohort=='liquid':
        df=df.loc[df.liquid]
    df=df.sort_values(['date',score,'symbol'],ascending=[True,False,True]).reset_index(drop=True)
    group=df.groupby('date',sort=False)
    df['rank']=group.cumcount()+1
    df['size']=group.symbol.transform('size')
    df['percentile']=(df['size']-df['rank']+1)/df['size']*100
    for bins in (5,10):
        df[f'bin_{bins}']=bins-((df['rank']-1)*bins//df['size'])
    return df


def bin_returns(df, bins):
    field=f'bin_{bins}'
    daily=df.groupby(['date',field])[TARGET].mean().reset_index()
    means=daily.groupby(field)[TARGET].agg(['mean','count'])
    series=[{'bin':i,'mean':row['mean'],'sessions':row['count']} for i,row in means.reindex(range(1,bins+1)).iterrows()]
    valid=daily.loc[daily[TARGET].notna(),'date']
    return {'bins':series,'spread':series[-1]['mean']-series[0]['mean'],
            'start':iso(valid.min()),'end':iso(valid.max())}


def latest_rows(df, features, old, cohort):
    current=df.loc[df.date.eq(df.date.max())].drop(columns=[TARGET,f'score_{cohort}','bin_10']).rename(columns={'bin_5':'quintile'})
    current=current.merge(features,on=['symbol','date'],validate='one_to_one',how='left')
    previous=df.loc[df.date.eq(old)].set_index('symbol')['rank']
    current['prior_rank']=current.symbol.map(previous)
    current['rank_change']=current.prior_rank-current['rank']
    percentiles={f:current[f].rank(pct=True)*100 for f in PROFILE}
    # Turnover is the existing research cross-sectional percentile, not a new raw rank.
    percentiles['turnover']=current['cross_sec_turnover_pctile']*100
    for f, values in percentiles.items():
        current[f'{f}_percentile']=values
    return current.drop(columns='cross_sec_turnover_pctile')


def ranking_material(root, db, tape, market_paths, output, snapshot_path=SNAP, refresh=None):
    dates=pd.DatetimeIndex(tape.date.unique()).sort_values()
    latest=dates[-1]
    old=dates[-HORIZON-1] if len(dates)>HORIZON else pd.NaT
    grid=dates[:-HORIZON-1:HORIZON].union(pd.DatetimeIndex([x for x in (old,latest) if pd.notna(x)]))
    snapshot=pd.read_parquet(root/snapshot_path, columns=['date','symbol','liquid',*PROFILE,'cross_sec_turnover_pctile'])
    active=tape.loc[tape.date.eq(latest),['symbol','liquid']]
    snapshot=snapshot.loc[snapshot.date.eq(latest)].copy()
    same=snapshot.merge(active,on='symbol',suffixes=('_snapshot','_tape'),validate='one_to_one')
    if not same.liquid_snapshot.eq(same.liquid_tape).all():
        raise ValueError('Latest liquid flags disagree with feature snapshot')
    if refresh is not None and (len(same)!=len(active) or len(same)!=len(snapshot)):
        raise ValueError('Refreshed feature keys disagree with the scored universe.')
    snapshot=snapshot.drop(columns='liquid')
    db.register('active',active)
    common='CREATE TEMP TABLE latest_quotes AS SELECT v.symbol, v.series, v.isin, v.name, v.close, v.turnover turnover_value, v.date close_date FROM read_parquet(?) v JOIN active USING (symbol)'
    unique=' QUALIFY count(*) OVER (PARTITION BY v.symbol)=1'
    if refresh is None:
        db.execute(common+' JOIN read_parquet(?) p ON v.symbol=p.symbol AND v.series=p.series AND v.date=p.date WHERE v.date=?'+unique,
                   [str(market_paths[-1]),str(root/PANEL),latest.date()])
    else:
        db.execute(common+" WHERE v.date=? AND v.series='EQ'"+unique,[str(market_paths[-1]),latest.date()])
    quotes=db.sql('SELECT symbol, name, close, turnover_value, close_date FROM latest_quotes').df()
    if refresh is not None and len(quotes)!=len(active):
        raise ValueError('A refreshed ranked stock lacks an exact-date vendor quote.')
    snapshot=snapshot.merge(quotes,on='symbol',how='left',validate='one_to_one')
    ranks={}; bins={}; counts={}
    with sqlite3.connect(output/'stock_history.sqlite') as history:
        if refresh is None:
            prices=db.execute('SELECT v.symbol, strftime(v.date, \'%Y-%m-%d\') date, v.adj_close AS close FROM read_parquet(?) v JOIN latest_quotes q ON v.symbol=q.symbol AND v.series=q.series AND v.isin=q.isin WHERE v.date BETWEEN ? AND ? AND v.adj_close>0 QUALIFY count(*) OVER (PARTITION BY v.symbol,v.date)=1 ORDER BY v.symbol,v.date',
                              [[str(p) for p in market_paths],(latest-pd.DateOffset(years=3)).date(),latest.date()]).df()
        else:
            prior_factors=pd.DataFrame(list(refresh['older_adjustment_multipliers'].items()),columns=['symbol','factor'])
            prior_factors['symbol']=prior_factors.symbol.astype(str)
            prior_factors['factor']=prior_factors.factor.astype(float)
            db.register('prior_factors',prior_factors)
            prices=db.execute("""SELECT v.symbol, strftime(v.date,'%Y-%m-%d') date,
                         CASE WHEN year(v.date)<? THEN v.adj_close*coalesce(f.factor,1) ELSE v.adj_close END AS close
                     FROM read_parquet(?) v JOIN latest_quotes q
                       ON v.symbol=q.symbol AND v.series=q.series AND v.isin=q.isin
                     LEFT JOIN prior_factors f ON v.symbol=f.symbol
                     WHERE v.date BETWEEN ? AND ? AND v.adj_close>0
                     QUALIFY count(*) OVER (PARTITION BY v.symbol,v.date)=1 ORDER BY v.symbol,v.date""",
                     [pd.Timestamp(refresh['research_end']).year,[str(p) for p in market_paths],(latest-pd.DateOffset(years=3)).date(),latest.date()]).df()
            db.unregister('prior_factors')
        prices.to_sql('price_history',history,index=False,if_exists='replace')
        history.execute('CREATE UNIQUE INDEX price_lookup ON price_history(symbol,date)')
        for cohort in COHORTS:
            scored=ranked(tape,cohort)
            if scored.empty:
                raise ValueError(f'Empty scored cohort {cohort}')
            bins[cohort]={str(n):bin_returns(scored,n) for n in (5,10)}
            index=scored.loc[scored.symbol.isin(active.symbol)&scored.date.isin(grid),['symbol','date','percentile','rank','size']].copy()
            index['date']=index.date.dt.strftime('%Y-%m-%d')
            index['cohort']=cohort
            index.to_sql('rank_history',history,index=False,if_exists='append')
            counts[f'rank_history_{cohort}']=len(index)
            now=latest_rows(scored,snapshot,old,cohort)
            ranks[cohort]=now.to_dict(orient='records')
            counts[cohort]=len(now)
        history.execute('CREATE UNIQUE INDEX rank_lookup ON rank_history(symbol,cohort,date)')
    db.execute('DROP TABLE latest_quotes')
    db.unregister('active')
    return ranks,bins,counts,{'rows':len(prices),'first':prices.date.min(),'last':prices.date.max()},iso(old),iso(snapshot.date.max())


def fold_lineage(db, root, as_of):
    path=str(root/PANEL)
    sessions=pd.DatetimeIndex(db.execute('SELECT DISTINCT date FROM read_parquet(?) ORDER BY date',[path]).fetchnumpy()['date'])
    cutoff=pd.Timestamp(pd.Timestamp(as_of).year,1,1)
    embargo=sessions[sessions.searchsorted(cutoff)-HORIZON]
    chosen=pd.DataFrame({'date':sessions[::10]})
    db.register('fit_grid',chosen)
    result=db.execute(f'SELECT max(date) FROM read_parquet(?) JOIN fit_grid USING(date) WHERE date < ? AND target_realization_date_21d < ? AND is_nominal_target_valid_21d AND {TARGET} IS NOT NULL',
                      [path,embargo.to_pydatetime(),cutoff.to_pydatetime()]).fetchall()[0][0]
    db.unregister('fit_grid')
    return {'year':cutoff.year,'model':MODEL,'calendar_training_end':iso(cutoff-pd.Timedelta(days=1)),
            'last_fit_observation':iso(result),'embargo_starts':iso(embargo),'horizon':HORIZON}


def study_evidence(root, tape, bins, refresh=None):
    baseline=read(root,refresh['baseline'] if refresh else EXP+'baseline.json')
    comparison=[]
    walker=read(root,WALK)
    comparisons_by_name=walker['overall']
    for name, metrics in comparisons_by_name.items():
        label,_,suffix=name.partition(' [')
        cohort='liquid' if suffix=='liquid]' else 'full'
        comparison.append({'model':label,'cohort':cohort,'selected':label==MODEL,'start':iso(tape.date.min()),
                           'end':iso(refresh['research_end'] if refresh else tape.date.max()),'source':WALK,
                           **{k:metrics.get(k) for k in ('ic','nonoverlap_ic','spread')}})
    replay=read(root,LEGACY)['F8_direct_log']['2024–2026']
    comparison.append({'model':'Legacy F8 archived replay','cohort':'full','selected':False,'start':'2024',
                       'end':'2026','source':LEGACY,**{k:replay.get(k) for k in ('ic','nonoverlap_ic','spread')}})
    baskets={}
    for policy, suffix in [('observed','_observed'),('complete','')]:
        path=refresh['basket_'+policy] if refresh else EXP+f'basket_win_rate{suffix}.json'
        raw=read(root,path)
        baskets[policy]={'source':path,'definition':raw['return_type'],'random':raw['random_baseline'],
                         'cohorts':{c:{'start':g['periods'][0]['date'],'end':g['periods'][-1]['date'],
                                      **{k:g[k] for k in ('strategy','random_equal_weight')}} for c in COHORTS for g in [raw[c]]}}
    return {'start':iso(tape.date.min()),'end':refresh['maturity']['end'] if refresh else iso(tape.date.max()),'baseline':baseline,'bins':bins,
            'baskets':baskets,'comparison':comparison,**({'maturity':refresh['maturity']} if refresh else {})}


def limits_data(root, db):
    registry=read(root,REGISTRY)
    fields=coverage(root)
    registered=registry['features']
    present=sorted(set(registered)-set(fields['absent_from_schema']))
    quoted=', '.join(f'count("{k}")' for k in present)
    total,*counts=db.execute(f'SELECT count(*), {quoted} FROM read_parquet(?)',[str(root/PANEL)]).fetchall()[0]
    nonnull=dict(zip(present,counts))
    family=[{'name':family_id,'registered':len(row['features']),
             'physical':sum(f in nonnull for f in row['features']),
             'populated':sum(nonnull.get(f,0)>0 for f in row['features']),
             'fields':[{'name':f,'coverage':nonnull[f]/total if f in nonnull else None} for f in row['features']]}
            for family_id,row in registry['families'].items()]
    table=(root/'DATASET_VALUE_REPORT.md').read_text()
    verdicts=[]
    for line in table.splitlines():
        if re.match(r'^\| [A-I]\. ',line):
            name, provenance, verdict, full, liquid, years=[v.strip().replace('**','').replace('`','') for v in line.strip('|').split('|')]
            verdicts.append(dict(dataset=name,decision=verdict,coverage=provenance,full=full,liquid=liquid,years=years))
    report=(root/'FIX_REPORT.md').read_text()
    counts=re.search(r'(\d+) fixed, (\d+) partial, (\d+) entirely blocked',report)
    audit=(root/'STOCKREASON_SYSTEM_AUDIT.md').read_text()
    block=report.split('## Blocked follow-up work',1)[1].split('## Changed numbers',1)[0]
    open_items=[dict(title=m.group(1),detail=m.group(2)) for m in re.finditer(r'^- \*\*(.+?):\*\* (.+)$',block,re.M)]
    # Publish only the original issue headings. Details contain retired terminology and dated implementation constraints.
    open_topics=[item['title'].removesuffix(':') for item in open_items]
    walker=read(root,WALK)['overall']
    archived=read(root,LEGACY)
    t1=walker[MODEL+' [full]']
    comparisons=[v['2024–2026'] for k,v in archived.items() if k!='no_change' and v['2024–2026'].get('mae') is not None]
    return {'registry':{**fields,'families':family,'model_inputs':len(read(root,WALK)['features'])+len(read(root,WALK)['extra'])},
            'verdicts':verdicts,
            'audit':{'findings':len(set(re.findall(r'^### (F-\d+) ',audit,re.M))),
                     'fixed':int(counts[1]),'partial':int(counts[2]),'entirely_blocked':int(counts[3]),'open_items':open_topics},
            'unsuccessful':{'reference_mae':archived['no_change']['2024–2026']['mae'],
                            'lowest_model_mae':min(v['mae'] for v in comparisons),
                            'direction_score':t1['accuracy'],'direction_base':t1['base'],
                            'calibration_skill':walker['Calibrated Top/Bottom 20% [full]']['bss'],
                            'early_configurations':sum(len(v['variants']) for v in read(root,STUDY)['results'].values()),
                            'late_choice':read(root,EXP+'late_selection.json').get('chosen')},
            'actions':read(root,EXP+'diagnostic_actions.json'),
            'liquidity':{k:v for k,v in read(root,EXP+'diagnostic_liquidity_attrition.json').items()
                         if k in ('vendor_comparison_days','mean_intersection','mean_jaccard','inactive_symbols')}}


def ticker_key(series):
    return series.astype('string').str.strip().str.upper().str.removesuffix('.NS')


def pilot_data(root, include_intervals):
    news=pd.read_parquet(root/NEWS,columns=['ticker','title','source','timestamp','date'])
    tone=pd.read_parquet(root/SENTIMENT,columns=['ticker','date','news_count','sentiment_mean'])
    for frame in (news,tone):
        frame['symbol']=ticker_key(frame.pop('ticker'))
    news=news.sort_values('timestamp',ascending=False)
    safe=news.loc[~news.title.fillna('').str.contains(FORBIDDEN)&~news.source.fillna('').str.contains(FORBIDDEN)]
    history=pd.read_parquet(root/PILOT_PRICES,columns=['ticker','date'])
    raw=pd.read_parquet(root/RAW_PILOT,columns=['ticker','date'])
    pilot={}
    hub=None
    if include_intervals and root==ROOT:
        from api.data_hub import StockReasonDataHub
        hub=StockReasonDataHub()
    for symbol, group in news.groupby('symbol'):
        subset=tone.loc[tone.symbol.eq(symbol)].sort_values('date')
        item={'news_end':iso(group.date.max()),'sentiment_end':iso(subset.date.max()),
              'headlines':safe.loc[safe.symbol.eq(symbol),['title','source','date','timestamp']].to_dict(orient='records'),
              'sentiment':subset[['date','news_count','sentiment_mean']].to_dict(orient='records'),
              'interval':None,'interval_reason':'No eligible calibrated interval from the saved pilot price history.'}
        if hub:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    profile=hub.get_stock_risk_profile(symbol)
                band=next((v for v in profile['conformal_intervals'] if v['coverage_label']=='80%'), None)
                if band and all(pd.notna(band[k]) for k in ('return_lower','return_upper','empirical_coverage')):
                    item['interval']={'as_of':profile['as_of_date'],'horizon':profile['horizon_days'],
                                      'lower':band['return_lower'],'upper':band['return_upper'],
                                      'nominal_coverage':band['nominal_coverage'],'observed_coverage':band['empirical_coverage']}
                    item['interval_reason']=None
            except (KeyError,ValueError,ArithmeticError) as error:
                print(f'Pilot risk unavailable for {symbol}: {type(error).__name__}')
        pilot[symbol]=item
    return pilot,{'news':iso(news.date.max()),'sentiment':iso(tone.date.max()),'pilot_prices':iso(history.date.max()),
                  'pilot_raw':iso(raw.date.max()),'pilot_price_symbols':sorted(ticker_key(history.ticker).dropna().unique().tolist()),
                  'headline_rows':len(news),'sentiment_rows':len(tone),'excluded_headlines':len(news)-len(safe)}


def source_facts(root, paths, db, evidence):
    """Read metadata without loading source frames for the request-time service."""
    facts={}
    for name in paths:
        path=root/name
        record={}
        if path.suffix=='.parquet':
            parquet=pq.ParquetFile(path)
            names=parquet.schema_arrow.names
            record['rows']=parquet.metadata.num_rows
            field=next((k for k in ('date','Date','timestamp') if k in names),None)
            if field:
                limit=db.execute(f'SELECT max("{field}") FROM read_parquet(?)',[str(path)]).fetchall()[0][0]
                record['as_of']=iso(limit)
        elif path.suffix=='.json':
            raw=read(root,name)
            if name==REGISTRY:
                record['rows']=len(raw['features'])
                stamp=raw.get('execution_date')
                if stamp and re.match(r'^\d{4}-\d{2}-\d{2}',str(stamp)):
                    record['as_of']=iso(stamp)
            else:
                record['as_of']=evidence['end']
                if name in (STUDY, EXP+'late_selection.json'):
                    record['as_of']='2023' if name==STUDY else None
                if 'overall' in raw:
                    record['rows']=len(raw['overall'])
                elif 'periods' in raw.get('full',{}):
                    record['rows']=sum(len(raw[c]['periods']) for c in COHORTS)
                    record['as_of']=max(raw[c]['periods'][-1]['date'] for c in COHORTS)
                elif 'results' in raw:
                    record['rows']=len(raw['results'])
                else:
                    record['rows']=len(raw)
        facts[name]=record
    return facts


def build(root, output, include_intervals=True, refresh=None):
    output.mkdir(parents=True,exist_ok=True)
    script_commit=subprocess.check_output(['git','log','-1','--format=%H','--','scripts/dashboard/build_dashboard_data.py'],cwd=ROOT,text=True).strip()
    built_at=datetime.now(UTC).isoformat()
    tape_path=refresh['tape'] if refresh else TAPE
    snapshot_path=refresh['features'] if refresh else SNAP
    try:
        tape=pd.read_parquet(root/tape_path)
    except OSError:
        tape=pd.DataFrame()
    if tape.empty:
        manifest={'version':2,'status':'unavailable','reason':'The saved score tape is missing or contains no observations.',
                  'built_at':built_at,'build_commit':script_commit,'artifacts':{},'sources':{}}
        publish_unavailable(output,manifest)
        return manifest
    if tape.duplicated(['date','symbol']).any() or tape.score_full.notna().sum()==0:
        raise ValueError('Score tape cannot form a unique full-universe snapshot')
    latest=iso(tape.date.max())
    minimum_year=pd.Timestamp(latest).year-3
    market_paths=[p for p in sorted((root/'data/indian-markets/prices_adjusted').glob('nse_*.parquet'))
                  if minimum_year<=int(p.stem.split('_')[-1])<=pd.Timestamp(latest).year]
    if refresh:
        overrides = [root / part for part in refresh.get('adjusted_partitions', [refresh['adjusted_prices']])]
        market_paths = sorted({path.name: path for path in market_paths + overrides}.values())
    if not market_paths:
        raise FileNotFoundError('Vendor price partitions are unavailable')
    sources=[TAPE,SNAP,PANEL,WALK,LEGACY,REGISTRY,'DATASET_VALUE_REPORT.md','FIX_REPORT.md','STOCKREASON_SYSTEM_AUDIT.md',
             EXP+'baseline.json',EXP+'basket_win_rate.json',EXP+'basket_win_rate_observed.json',EXP+'diagnostic_actions.json',
             EXP+'diagnostic_liquidity_attrition.json',STUDY,EXP+'late_selection.json',PILOT_PRICES,RAW_PILOT,NEWS,SENTIMENT,
             'data/raw/indices/nifty_50.parquet','data/external/sector_indices/NIFTY_50.parquet',
             *[str(p.relative_to(root)) for p in market_paths]]
    if refresh:
        sources+=list(dict.fromkeys([tape_path,snapshot_path,refresh['baseline'],refresh['basket_observed'],
                                     refresh['basket_complete'],refresh['model_manifest'],*refresh['supporting_sources']]))
    source_map={p:{'sha256':sha(root/p),'bytes':(root/p).stat().st_size} for p in sources}
    with TemporaryDirectory(dir=output) as scratch:
        tmp=Path(scratch)
        db=duckdb.connect(config={'threads':2,'memory_limit':'1400MB'})
        ranks,bins,counts,prices,prior,snapshot=ranking_material(root,db,tape,market_paths,tmp,snapshot_path,refresh)
        lineage=fold_lineage(db,root,latest)
        if refresh and lineage['year'] == 2027:
            fold = read(root, refresh['model_manifest'])
            lineage.update(calendar_training_end=fold['calendar_training_cutoff'],
                           embargo_starts=fold['embargo_starts'],
                           last_fit_observation=fold['records']['full']['last_fit_date'])
        evidence=study_evidence(root,tape,bins,refresh)
        limits=limits_data(root,db)
        pilot,pilot_stats=pilot_data(root,include_intervals)
        for path, facts in source_facts(root,sources,db,evidence).items():
            source_map[path].update(facts)
        db.close()
        write(tmp/'rankings_latest.json',{'cohorts':ranks,'prior_date':prior,'bands':BANDS})
        write(tmp/'evidence.json',evidence)
        write(tmp/'limits.json',limits)
        write(tmp/'pilot.json',{'symbols':pilot,'coverage':pilot_stats})
        records={
            'rankings_latest.json':counts['full']+counts['liquid'],
            'stock_history.sqlite':prices['rows']+sum(counts[f'rank_history_{c}'] for c in COHORTS),
            'evidence.json':len(evidence['comparison']),
            'limits.json':len(limits['verdicts']),
            'pilot.json':len(pilot),
        }
        price_end=prices['last']
        source_dates={
            'Saved rankings':(tape_path,latest),'Feature snapshot':(snapshot_path,snapshot),
            'Adjusted price history':(str(market_paths[-1].relative_to(root)),price_end),
            'Walk-forward evidence':(WALK,refresh['research_end'] if refresh else evidence['end']),
            'Pilot prices':(PILOT_PRICES,pilot_stats['pilot_prices']),
            'Pilot headlines':(NEWS,pilot_stats['news']),
            'Pilot sentiment':(SENTIMENT,pilot_stats['sentiment']),
        }
        for _,(path, day) in source_dates.items():
            source_map[path]['as_of']=day
        for path, n in [(tape_path,len(tape)),(snapshot_path,counts['full']),(NEWS,pilot_stats['headline_rows']),
                        (SENTIMENT,pilot_stats['sentiment_rows'])]:
            source_map[path]['rows']=n
        manifest={'version':2,'status':'available','as_of':latest,'built_at':built_at,'build_commit':script_commit,
                  'sources':source_map,'freshness_sources':source_dates,'lineage':lineage,'counts':counts,'prices':prices,
                  'artifacts':{name:{'sha256':sha(tmp/name),'rows':rows,
                                     'as_of':pilot_stats['news'] if name=='pilot.json' else latest}
                               for name,rows in records.items()}}
        if refresh:
            manifest['refresh']=refresh
        for name in records:
            (tmp/name).replace(output/name)
        write(tmp/'manifest.json',manifest)
        (tmp/'manifest.json').replace(output/'manifest.json')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/derived/dashboard')
    args=parser.parse_args()
    try:
        result=build(ROOT,args.output)
    except (OSError,ValueError,KeyError,duckdb.Error) as error:
        args.output.mkdir(parents=True,exist_ok=True)
        publish_unavailable(args.output,{'version':2,'status':'unavailable','reason':f'Build failed: {type(error).__name__}.',
                                            'built_at':datetime.now(UTC).isoformat(),'artifacts':{},'sources':{}})
        print(error,file=sys.stderr)
        raise SystemExit(1) from error
    print(json.dumps({k:v for k,v in result.items() if k not in ('artifacts','sources')},indent=2,default=str))
