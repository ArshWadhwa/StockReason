"""Explain the parity blockers and count ownership coverage without scoring."""
import argparse
from pathlib import Path
import sys

import duckdb
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.refresh.parity import feature_stats
from scripts.refresh.refresh_scores import write
from src.features.ownership import load_clean_shareholding_data


def inspect(root, staged):
    db=duckdb.connect(config={'threads':2,'memory_limit':'1200MB'})
    canonical=root/'data/processed/canonical_panel.parquet'
    adjusted=[str(root/f'data/indian-markets/prices_adjusted/nse_{year}.parquet') for year in (2025,2026)]
    syntax="""SELECT p.date,p.symbol,p.hl_spread,p.vol_ratio_20d,p.volume,
         a.volume AS vendor_volume,a.close,a.adj_close,a.high,a.low,a.prev_close
         FROM read_parquet(?) p JOIN read_parquet(?) a USING(date,symbol,series)
         WHERE p.date>=date '2025-01-01' ORDER BY p.symbol,p.date"""
    sample=db.execute(syntax,[str(canonical),adjusted]).df()
    db.close()
    g=sample.groupby('symbol',sort=False)
    current=g.vendor_volume.transform(lambda v:v.rolling(20,min_periods=10).mean())
    lagged=g.vendor_volume.transform(lambda v:v.shift().rolling(20,min_periods=10).mean())
    test={
        'hl_range_div_close':(sample.high-sample.low)/sample.close,
        'hl_range_div_previous_close':(sample.high-sample.low)/sample.prev_close,
        'hl_range_div_midpoint':2*(sample.high-sample.low)/(sample.high+sample.low),
        'hl_range_div_low':(sample.high-sample.low)/sample.low,
        'hl_range_div_adjusted_close':(sample.high-sample.low)/sample.adj_close,
        'volume_ratio_including_today':sample.vendor_volume/current,
        'volume_ratio_plus_one':sample.vendor_volume/(current+1.0),
        'volume_ratio_prior_days':sample.vendor_volume/lagged,
    }
    start=sorted(sample.date.unique())[-60]
    keep=sample.date.ge(start)
    stats={}
    for key,val in test.items():
        recorded='hl_spread' if key.startswith('hl_') else 'vol_ratio_20d'
        table=sample.loc[keep,[recorded]]
        stats[key]=feature_stats(table,val.loc[keep].to_frame(recorded),[recorded])[recorded]
    raw=pd.read_parquet(staged/'nse/year=2026/nse_2026.parquet',columns=['date','symbol','series'])
    raw['date']=pd.to_datetime(raw.date)
    day=sample.date.max()
    new=raw.loc[raw.date.gt(day) & raw.series.eq('EQ'),['date','symbol']].sort_values('date').copy()
    filings=load_clean_shareholding_data(str(root/'data/_flat.csv'))[['symbol','publication_date']]
    filings=filings.dropna().sort_values('publication_date').copy()
    filings['symbol']=filings.symbol.astype(new.symbol.dtype)
    filings['publication_date']=filings.publication_date.astype(new.date.dtype)
    new=pd.merge_asof(new,filings,by='symbol',left_on='date',right_on='publication_date')
    new['missing']=new.publication_date.isna()
    new['stale']=new.date.sub(new.publication_date).dt.days.gt(120)
    new['eligible']=~new['missing']&~new.stale
    coverage={str(d.date()):{'candidate_EQ_rows':len(v),'missing':int(v['missing'].sum()),
                            'stale':int(v.stale.sum()),'eligible':int(v.eligible.sum())} for d,v in new.groupby('date')}
    return {'window_start':str(pd.Timestamp(start).date()),'candidate_formula_checks':stats,
            'volume_source_disagreements':int(sample.loc[keep].volume.ne(sample.loc[keep].vendor_volume).sum()),
            'ownership_population':'All staged EQ rows after frozen rank date. Diagnostic only, never treated as the T1 universe.',
            'ownership_by_date':coverage}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    write(args.output,inspect(ROOT,args.stage))
