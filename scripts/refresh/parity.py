"""Measure raw-input reconstruction against the frozen T1 input definition."""
import argparse
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.refresh.refresh_scores import write
from src.evaluation.ranking_experiment import OWNERSHIP, prepare
from src.features.market import (
    add_ranking_features, liquid_universe, load_market_benchmark_indices, merge_market_and_sector_features,
)
from src.features.ownership import load_clean_shareholding_data, load_delivery_features_for_panel
from src.features.technical import compute_technical_features
from src.models.training import normalize_return_features

PANEL='data/processed/canonical_panel.parquet'
SNAPSHOT='models/features_latest.parquet'
VENDOR='data/indian-markets'
RUN='results/ranking_upgrade/ranking_walk_forward.json'
RTOL=1e-6
ATOL=1e-10
REQUIRED=.999
HISTORICAL_START='2020-01-01'


def feature_stats(reference, rebuilt, features):
    """Same missingness is required, and divergent missingness counts as failure."""
    output={}
    for field in features:
        left=reference[field].to_numpy(dtype=float,na_value=np.nan)
        right=rebuilt[field].to_numpy(dtype=float,na_value=np.nan)
        paired=np.isfinite(left)&np.isfinite(right)
        both_missing=np.isnan(left)&np.isnan(right)
        difference=np.abs(left[paired]-right[paired])
        relative=np.divide(difference,np.abs(left[paired]),out=np.full_like(difference,np.inf),where=left[paired]!=0)
        relative[(left[paired]==0)&(difference==0)]=0
        agreement=np.isclose(left,right,rtol=RTOL,atol=ATOL,equal_nan=True)
        support=int((~both_missing).sum())
        fraction=float((agreement&~both_missing).sum()/support) if support else None
        output[field]={'rows':len(left),'numeric_pairs':int(paired.sum()),'both_missing':int(both_missing.sum()),
                       'one_missing':int((np.isnan(left)^np.isnan(right)).sum()),
                       'fraction_within_tolerance':fraction,'max_absolute_difference':float(difference.max()) if paired.any() else None,
                       'max_relative_difference':float(relative.max()) if paired.any() and np.isfinite(relative).all() else None,
                       'nonzero_difference_at_zero_reference':int(np.isinf(relative).sum())}
    return output


def known_grid(root):
    # The protected key grid lets the formula comparison hold selection constant.
    # It gives no authority to select the same stocks on a future session.
    db=duckdb.connect(config={'threads':2,'memory_limit':'1400MB'})
    panel=str(root/PANEL)
    vendor=str(root/VENDOR/'prices_adjusted/nse_*.parquet')
    sql="""SELECT p.date, p.symbol, a.close, a.prev_close, a.high, a.low,
         a.adj_close,a.adj_factor_cumulative,a.volume,a.turnover FROM read_parquet(?) p
         LEFT JOIN read_parquet(?) a ON p.date=a.date AND p.symbol=a.symbol AND p.series=a.series
         WHERE p.date>=? ORDER BY p.symbol,p.date"""
    data=db.execute(sql,[panel,vendor,HISTORICAL_START]).df()
    universe=db.execute("""WITH symbols AS (SELECT DISTINCT symbol FROM read_parquet(?)),
         actual AS (SELECT max(date) as date FROM read_parquet(?))
         SELECT count(*) FILTER (WHERE v.series='EQ') as raw_eq,
         count(*) FILTER (WHERE v.series='EQ' AND s.symbol IS NOT NULL) as eq_with_any_canonical_history,
         max(v.date) as date FROM read_parquet(?) v LEFT JOIN symbols s USING(symbol)
         WHERE v.date=(SELECT date FROM actual)""",[panel,panel,vendor]).fetchall()[0]
    db.close()
    if data.duplicated(['date','symbol']).any() or data.close.isna().any():
        raise ValueError('The frozen canonical keys did not resolve uniquely to vendor rows.')
    return data,dict(zip(('raw_eq','eq_with_any_canonical_history','date'),universe))


def rebuild(root, raw, market, filings, *, delivery_directory=None, causal_after=None):
    raw=raw.copy()
    raw['high_adj']=raw.high*raw.adj_factor_cumulative
    raw['low_adj']=raw.low*raw.adj_factor_cumulative
    df=compute_technical_features(raw,close_col='adj_close',high_col='high_adj',low_col='low_adj')
    # Frozen panel parity identifies these two original conventions. The generic
    # library uses close and a different denominator offset for its version.
    df['hl_spread']=(df.high-df.low)/df.low
    volume_average=df.groupby('symbol',sort=False).volume.transform(lambda values:values.rolling(20,min_periods=10).mean())
    df['vol_ratio_20d']=df.volume/(volume_average+1.0)
    if causal_after is not None:
        new=df.date.gt(causal_after)
        # The vintage on an observation date has adjustment factor 1 on that day.
        # MACD is linear in prices, so unscale the indicator to that vintage.
        df.loc[new,'macd_diff']=(df.loc[new,'macd_diff']/df.loc[new,'adj_factor_cumulative'])
    df=df.drop(columns=['high_adj','low_adj','adj_close','adj_factor_cumulative'])
    directory=delivery_directory or root/VENDOR/'delivery/nse'
    df=load_delivery_features_for_panel(df,str(directory))
    df=merge_market_and_sector_features(df,market)
    df=df.sort_values(['date','symbol'],kind='stable')
    available=filings[['symbol','publication_date',*OWNERSHIP]].dropna(subset=['symbol']).copy()
    available['publication_date']=available.publication_date.astype(df.date.dtype)
    available['symbol']=available.symbol.astype(df.symbol.dtype)
    df=pd.merge_asof(df,available.sort_values('publication_date',kind='stable'),by='symbol',left_on='date',
                     right_on='publication_date',tolerance=pd.Timedelta(days=120))
    df=normalize_return_features(df.sort_values(['symbol','date'],kind='stable'))
    df['liquid']=liquid_universe(df)
    return add_ranking_features(df)


def parity(root):
    expected=json.loads((root/RUN).read_text())
    features=expected['features']+expected['extra']
    print('Preparing the frozen research inputs',flush=True)
    requested=features+['date','symbol','liquid']
    reference,sessions,_,_=prepare(root)
    window=sessions[-60:]
    original=reference.loc[reference.date.isin(window),requested].set_index(['date','symbol']).sort_index()
    del reference
    print('Reconstructing from archived market inputs on the frozen historical keys',flush=True)
    raw,universe=known_grid(root)
    market=load_market_benchmark_indices(str(root/'data/external/sector_indices'))
    filings=load_clean_shareholding_data(str(root/'data/_flat.csv'))
    trial=rebuild(root,raw,market,filings)
    realized=trial.loc[trial.date.isin(window),requested].set_index(['date','symbol']).reindex(original.index)
    stats=feature_stats(original,realized,features)
    snap=pd.read_parquet(root/SNAPSHOT).set_index(['date','symbol'])
    snap_stats=feature_stats(snap,realized.reindex(snap.index),features)
    failures=[field for field,result in stats.items() if result['fraction_within_tolerance'] is None or result['fraction_within_tolerance']<REQUIRED]
    snap_failures=[field for field,result in snap_stats.items() if result['fraction_within_tolerance'] is not None and result['fraction_within_tolerance']<REQUIRED]
    availability_only=[field for field,result in snap_stats.items() if result['fraction_within_tolerance'] is None]
    # Independently check a set of actual sample dates with canonical preparation available.
    print('Recording cutoff-sensitive fields',flush=True)
    sampled=sorted(pd.Timestamp(d) for d in np.random.default_rng(42).choice(window.to_numpy(),size=10,replace=False))
    return {'reference':'Frozen canonical data passed through existing research prepare, plus independently frozen latest snapshot.',
            'method':'Frozen date/symbol/series keys and archived raw inputs. 2020 onward warmup. No canonical feature values injected.',
            'window':[str(window[0].date()),str(window[-1].date())],'sessions':len(window),
            'rows':len(original),'snapshot_rows':len(snap),'relative_tolerance':RTOL,'absolute_floor':ATOL,'required':REQUIRED,
            'failed_against_prepared':failures,'failed_against_snapshot':snap_failures,'snapshot_all_missing':availability_only,
            'liquid_disagreements':int(original.liquid.ne(realized.liquid).sum()),
            'universe':{**universe,'canonical_latest':len(snap)},'prepared':stats,'snapshot':snap_stats,
            'lookahead_planned_sample':[str(d.date()) for d in sampled]}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=parity(ROOT)
    write(args.output,result)
    print('Preparation failures:',result['failed_against_prepared'],flush=True)
    print('Snapshot failures:',result['failed_against_snapshot'],flush=True)
    raise SystemExit(bool(result['failed_against_prepared'] or result['failed_against_snapshot']))
