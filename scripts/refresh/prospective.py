"""Construct the next feature rows with action factors known on each session."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.refresh.parity import PANEL, RUN, VENDOR, feature_stats, known_grid, rebuild
from scripts.refresh.refresh_scores import latest_score, write
from scripts.refresh.sources import market_paths
from src.features.market import load_market_benchmark_indices
from src.features.ownership import load_clean_shareholding_data

REQUIRED_TYPES=('split','bonus','dividend')


def action_steps(actions, bars):
    factors={}
    for (symbol, trading_day), events in actions.groupby(['symbol','ex_date']):
        factor=1.
        prior=bars.loc[bars.symbol.eq(symbol)&bars.date.lt(trading_day)].sort_values('date')
        for action in events.itertuples():
            if action.type=='split':
                z=action.face_value_to/action.face_value_from
            elif action.type=='bonus':
                z=action.ratio_den/(action.ratio_num+action.ratio_den)
            else:
                if prior.empty or action.cash_amount<=0:
                    raise ValueError('An after-close dividend lacks an evidenced price or amount.')
                z=1-action.cash_amount/prior.close.iloc[-1]
            if not 0<z<=1:
                raise ValueError('Invalid causal corporate-action factor.')
            factor*=z
        factors.setdefault(symbol,[]).append((trading_day,factor))
    return factors


def causal_rows(frame, steps):
    candidate=frame.copy()
    factor=np.ones(len(candidate))
    for symbol,events in steps.items():
        for d,m in events:
            use=(candidate.symbol.eq(symbol)&candidate.date.ge(d)).to_numpy()
            factor[use]/=m
    candidate['adj_factor_cumulative']=factor
    candidate['adj_close']=candidate.close*factor
    return candidate


def roster_check(root, stage):
    conn=duckdb.connect(config={'threads':2})
    frozen=str(root/PANEL)
    vendor=str(stage/'nse/year=2026/nse_2026.parquet')
    sql="""WITH o AS (SELECT date,symbol FROM read_parquet(?)),
          dates AS (SELECT DISTINCT date FROM o ORDER BY date DESC LIMIT 60),
          roster AS (SELECT DISTINCT symbol FROM o),
          actual AS (SELECT * FROM o WHERE date IN (SELECT date FROM dates)),
          expected AS (SELECT date,symbol FROM read_parquet(?) JOIN roster USING(symbol)
                       WHERE series='EQ' AND date IN (SELECT date FROM dates))
          SELECT count(*) filter(where actual.symbol is not null and expected.symbol is not null),
                 count(*) filter(where actual.symbol is null or expected.symbol is null)
          FROM actual FULL JOIN expected USING(date,symbol)"""
    match,disagreement=conn.execute(sql,[frozen,vendor]).fetchall()[0]
    names=set(conn.execute('SELECT DISTINCT symbol FROM read_parquet(?)',[frozen]).df().symbol)
    conn.close()
    if not match or disagreement:
        raise ValueError('The prospective EQ roster did not reproduce the last 60 dates.')
    return names,match


def inputs(root, stage, days):
    roster,match=roster_check(root,stage)
    cutoff=pd.Timestamp(latest_score(root,frozen=True))
    last=pd.Timestamp(days[-1])
    partitions = [market_paths(year) for year in range(cutoff.year, last.year + 1)]
    raw_old,_=known_grid(root)
    bars=pd.concat([pd.read_parquet(stage / paths[1]) for paths in partitions], ignore_index=True)
    bars['date']=pd.to_datetime(bars.date)
    bars=bars.loc[bars.series.eq('EQ')&bars.symbol.isin(roster)&bars.date.le(last)].sort_values(['symbol','date'])
    if bars.duplicated(['date','symbol']).any():
        raise ValueError('Duplicate staged EQ symbols per date.')
    actions=pd.concat([pd.read_parquet(stage / paths[3]) for paths in partitions], ignore_index=True)
    actions['ex_date']=pd.to_datetime(actions.ex_date)
    actions=actions.loc[actions.ex_date.gt(cutoff)&actions.ex_date.le(last)&actions.symbol.isin(roster)&actions.type.isin(REQUIRED_TYPES)]
    events=action_steps(actions,bars)
    data=bars.loc[bars.date.isin(pd.to_datetime(days))].copy()
    want=raw_old.columns.tolist()
    new=causal_rows(data,events)
    # Rebase raw_old only when its last observed adj_factor_cumulative already includes post-cutoff actions.
    future_shift={s:np.prod([f for _,f in steps]) for s,steps in events.items()}
    last_old_factor=raw_old.sort_values('date').groupby('symbol')['adj_factor_cumulative'].last().to_dict()
    rebase={s:last_old_factor[s] for s in future_shift if abs(last_old_factor.get(s,1.0)-1.0)>1e-6}
    if rebase:
        old_shift=raw_old.symbol.map(rebase).fillna(1.0).to_numpy(dtype=float)
        raw_old=raw_old.copy()
        raw_old['adj_factor_cumulative']=raw_old['adj_factor_cumulative']/old_shift
        raw_old['adj_close']=raw_old['adj_close']/old_shift
    adjustment=data.symbol.map(future_shift).fillna(1).to_numpy(dtype=float)
    if not np.allclose(new.adj_close,data.adj_close.to_numpy()/adjustment,rtol=1e-10,atol=1e-9):
        raise ValueError('New causal action factors differ from the stage on the verified roster.')
    if set(new.date)!=set(pd.to_datetime(days)):
        raise ValueError('At least one new date has no frozen-roster rows.')
    return raw_old,data,new[want],events,match,len(roster)


def make_delivery_cutoff(directory, new_file, days, parent):
    """Build one immutable view with every staged delivery row after the cutoff removed."""
    target=parent
    target.mkdir()
    year=new_file.parent.name
    for old in directory.iterdir():
        if old.name.startswith('year=') and old.name < year:
            (target/old.name).symlink_to(old.resolve())
    (target/year).mkdir()
    contents=pd.read_parquet(new_file)
    contents.loc[pd.to_datetime(contents.date).le(days)].to_parquet(target/year/new_file.name,index=False)
    return target


def build(root, stage, validation, output, evidence):
    checked=json.loads(validation.read_text())
    days=checked['acceptable_prefix']
    if not days or checked['global_blocks'] or checked['staging_run']!=stage.name:
        raise ValueError('No verified contiguous stock and market sessions.')
    old,raw,new,steps,matches,roster_size=inputs(root,stage,days)
    cutoff=pd.Timestamp(latest_score(root,frozen=True))
    sources=root/VENDOR/'delivery/nse'
    market=load_market_benchmark_indices(str(stage/'indices'))
    filings=load_clean_shareholding_data(str(root/'data/_flat.csv'))
    schema=json.loads((root/RUN).read_text())
    features=schema['features']+schema['extra']
    new_dates=pd.DatetimeIndex(new.date.unique()).sort_values()
    assert all(market.loc[market.date.eq(d), 'india_vix_level'].notna().any() for d in new_dates)
    with TemporaryDirectory(dir=output.parent,prefix='.delivery-view-') as scratch:
        delivery=Path(scratch)
        for year in (stage/'delivery/nse').glob('year=*'):
            if not (sources / year.name).exists():
                (delivery / year.name).symlink_to(year.resolve())
        for year in sources.glob('year=*'):
            file=next(year.glob('*.parquet'))
            alternative=stage/'delivery/nse'/year.name/file.name
            (delivery/year.name).mkdir()
            (delivery/year.name/file.name).symlink_to((alternative if alternative.exists() else file).resolve())
        full=pd.concat([old,new],ignore_index=True)
        candidates=rebuild(root,full,market,filings,delivery_directory=delivery,causal_after=cutoff)
        select=['date','symbol','close','liquid','publication_date',*features]
        newest=candidates.loc[candidates.date.gt(cutoff),select].set_index(['date','symbol']).sort_index()
        del candidates,full
        selected=sorted(pd.Timestamp(v) for v in np.random.default_rng(42).choice(new_dates.to_numpy(),size=min(10,len(new_dates)),replace=False))
        lookahead={}
        for t in selected:
            clipped=raw.loc[raw.date.le(t)]
            as_of=causal_rows(clipped,{key:[ev for ev in vals if ev[0]<=t] for key,vals in steps.items()})[list(old)]
            # Cut the equity observations, market rows and filing vintages. The delivery
            # loader's per-symbol windows are trailing, and the published dataset is immutable.
            stage_delivery=stage/market_paths(t.year)[2]
            truncated=make_delivery_cutoff(delivery,stage_delivery,t,delivery/('cutoff-'+t.strftime('%Y%m%d')))
            short=rebuild(root,pd.concat([old,as_of],ignore_index=True),market.loc[market.date.le(t)],
                          filings.loc[filings.publication_date.le(t)],delivery_directory=truncated,causal_after=cutoff)
            result=short.loc[short.date.eq(t),select].set_index(['date','symbol']).sort_index()
            reference=newest.loc[[t]]
            stats=feature_stats(reference,result.reindex(reference.index),features)
            mismatch=[k for k,v in stats.items() if v['fraction_within_tolerance'] not in (None,1.)]
            lookahead[str(t.date())]={'rows':len(result),'keys_match':reference.index.equals(result.index),
                                       'liquid_match':bool(reference.liquid.eq(result.liquid).all()),
                                       'failed':mismatch}
            print(t.date(),lookahead[str(t.date())],flush=True)
    if any(not v['keys_match'] or not v['liquid_match'] or v['failed'] for v in lookahead.values()):
        write(evidence,{'status':'lookahead_blocked','lookahead':lookahead})
        return False
    rows=newest.reset_index()
    coverage={}
    for day,g in rows.groupby('date'):
        coverage[str(day.date())]={'full':len(g),'liquid':int(g.liquid.sum()),
                                   'missing_or_stale_ownership':int(g.publication_date.isna().sum())}
    for col in features:
        rows[col]=rows[col].astype('float32').replace([np.inf,-np.inf],np.nan)
    if output.exists():
        raise FileExistsError(output)
    rows.to_parquet(output,index=False)
    with output.open('rb') as stream:
        signature=hashlib.file_digest(stream,'sha256').hexdigest()
    write(evidence,{'status':'verified','feature_sha256':signature,'roster_size':roster_size,'historical_roster_checks':matches,
                    'lookahead':lookahead,'challenge':'Cutoffs use verified accepted ex-date factors and trailing vintages.',
                    'daily':coverage,'corporate_action_factors':steps})
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=Path)
    parser.add_argument('validation',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('evidence',type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    raise SystemExit(not build(ROOT,args.stage,args.validation,args.output,args.evidence))
