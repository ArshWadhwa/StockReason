"""Validate the staged revision without altering frozen research data."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.refresh.sources import INDEX_FILES, market_paths

KEY = ['date','symbol','series']
RAW = ['open','high','low','close','last','prev_close','volume','turnover','trades']
PRICE = ['open','high','low','close']
INDEX_TOL = 1e-6


def load(path):
    result = pd.read_parquet(path)
    if 'date' in result:
        result['date'] = pd.to_datetime(result.date)
    return result


def exact_overlap(frozen, candidate, cutoff, columns):
    """Count missing keys and changed raw values. Equal-NaNs are preserved."""
    a=frozen.loc[frozen.date.le(cutoff),KEY+columns].set_index(KEY)
    b=candidate.loc[candidate.date.le(cutoff),KEY+columns].set_index(KEY)
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError('Overlap contains duplicate market keys.')
    both=a.index.intersection(b.index)
    first=a.loc[both]
    other=b.loc[both]
    different=~(first.eq(other)|(first.isna()&other.isna()))
    by_row=different.any(axis=1)
    return {'matched':len(both),'missing_in_stage':len(a.index.difference(b.index)),
            'new_historical_keys':len(b.index.difference(a.index)),
            'changed_rows':int(by_row.sum()),'changed_by_field':different.sum().to_dict(),
            'first_changed':str(first.loc[by_row].index.get_level_values('date').min().date()) if by_row.any() else None}


def adjusted_overlap(frozen, candidate, cutoff):
    a=frozen.loc[frozen.date.le(cutoff),KEY+['adj_close']].set_index(KEY)
    b=candidate.loc[candidate.date.le(cutoff),KEY+['adj_close']].set_index(KEY)
    both=a.index.intersection(b.index)
    prev,current=a.loc[both,'adj_close'], b.loc[both,'adj_close']
    diff=(current-prev).abs()
    change=diff.gt(0) | prev.isna().ne(current.isna())
    changes=pd.DataFrame({'frozen_adjusted_close':prev[change],'staged_adjusted_close':current[change],
                          'absolute_change':diff[change],'relative_change':(current/prev-1)[change]}).reset_index()
    return changes


def index_validation(old_path,new_path):
    old,new=pd.read_parquet(old_path),pd.read_parquet(new_path)
    if pq.ParquetFile(old_path).schema_arrow.remove_metadata()!=pq.ParquetFile(new_path).schema_arrow.remove_metadata():
        return {'ok':False,'reason':'Index Arrow schema differs.'},set()
    a=old.tail(60)
    b=new.reindex(a.index) if new.index.is_unique else pd.DataFrame(index=a.index,columns=a.columns,dtype=float)
    missing=int((~a.index.isin(new.index)).sum())
    same=np.isclose(a.to_numpy(dtype=float),b.to_numpy(dtype=float),rtol=INDEX_TOL,atol=1e-8,equal_nan=True)
    ok=new.index.is_unique and new.index.is_monotonic_increasing and missing==0 and bool(same.all()) and len(a)==60
    present=set(new.index[new.Close.notna() & new.Close.gt(0)])
    return {'ok':bool(ok),'previous_last':str(old.index.max().date()),'staged_last':str(new.index.max().date()),
            'overlap_dates':len(a),'missing_overlap_dates':missing,'different_cells':int((~same).sum()),
            'max_absolute_difference':float(np.nanmax(np.abs(a.to_numpy(dtype=float)-b.to_numpy(dtype=float)))) if missing<len(a) else None},present


def session_checks(raw, adjusted, delivery, reference_sessions, cutoff, upstream, index_dates):
    last_counts=raw.loc[raw.date.le(cutoff)&raw.series.eq('EQ')].groupby('date').size().tail(20)
    # A broad envelope flags corrupt truncation while allowing normal listing churn.
    expected=(int(last_counts.median()*.80),int(last_counts.median()*1.20))
    candidates=sorted({pd.Timestamp(day) for day in reference_sessions if cutoff<pd.Timestamp(day)<=upstream}|{upstream})
    checks=[]
    stopped=False
    for day in candidates:
        data=[table.loc[table.date.eq(day)&table.series.eq('EQ')] for table in (raw,adjusted,delivery)]
        r,a,d=data
        index_missing=[name for name,known in index_dates.items() if day not in known]
        reasons=[f'Missing exact-session {name}' for name in index_missing]
        if not expected[0]<=len(r)<=expected[1]:
            reasons.append('NSE EQ count is outside the recent envelope.')
        if (r[PRICE].le(0)|r[PRICE].isna()).any().any() or ((r.close<r.low)|(r.close>r.high)|(r.low>r.high)).any():
            reasons.append('Raw prices failed basic sanity.')
        if not a.loc[a.adj_close.le(0)|a.adj_close.isna()].empty or set(r.symbol)!=set(a.symbol):
            reasons.append('Missing, extra or invalid adjusted-price keys.')
        if any(frame.duplicated(KEY).any() for frame in data):
            reasons.append('Duplicate date/symbol/series keys.')
        if d.empty:
            reasons.append('Missing daily delivery file rows.')
        joined=d[KEY+['volume']].merge(r[KEY+['volume']],on=KEY,how='left',suffixes=('_delivery','_raw'))
        unequal=int(joined.volume_delivery.ne(joined.volume_raw).sum())
        if unequal:
            reasons.append('Delivery volume disagrees with raw EQ volume or the raw key is missing.')
        if stopped:
            reasons.append('An earlier session failed validation.')
        if reasons:
            stopped=True
        checks.append({'date':str(day.date()),'raw_eq_rows':len(r),'adjusted_eq_rows':len(a),
                       'delivery_eq_rows':len(d),'delivery_volume_mismatches':unequal,
                       'status':'rejected' if reasons else 'session_inputs_match','reasons':reasons})
    return checks,expected


def compare_stage(root, stage, local, upstream, adjustment_path):
    market=root/'data/indian-markets'
    names = market_paths(local.year)
    partitions = [market_paths(year) for year in range(local.year, upstream.year + 1)]
    cutoff, latest = pd.Timestamp(local), pd.Timestamp(upstream)
    schema = {name: pq.ParquetFile(market / names[i]).schema_arrow.remove_metadata() ==
                    pq.ParquetFile(stage / name).schema_arrow.remove_metadata()
              for paths in partitions for i, name in enumerate(paths)}
    raw, adj, delivery = [pd.concat([load(stage / paths[i]) for paths in partitions], ignore_index=True)
                          for i in range(3)]
    old_raw, old_adj, old_delivery = [load(market / name) for name in names[:3]]
    overlap={'raw':exact_overlap(old_raw,raw,cutoff,RAW),
             'raw_fields_in_adjusted':exact_overlap(old_adj,adj,cutoff,RAW),
             'delivery':exact_overlap(old_delivery,delivery,cutoff,['volume','delivery_qty','delivery_pct'])}
    changes=adjusted_overlap(old_adj,adj,cutoff)
    changes.to_parquet(adjustment_path,index=False)
    report={'same_schemas':schema,'overlap':overlap,
            'adjusted_close':{'changed_rows':len(changes),'symbols':int(changes.symbol.nunique()),
                              'first_changed':str(changes.date.min().date()) if len(changes) else None,
                              'last_changed':str(changes.date.max().date()) if len(changes) else None,
                              'max_absolute_change':float(changes.absolute_change.max()) if len(changes) else None,
                              'max_absolute_relative_change':float(changes.relative_change.abs().max()) if len(changes) else None,
                              'details':str(adjustment_path.relative_to(root))}}
    report['indexes']={}
    available={}
    for name in INDEX_FILES:
        report['indexes'][name],available[name]=index_validation(root/'data/external/sector_indices'/name,stage/'indices'/name)
    days=set(raw.date)|set(adj.date)|set(delivery.date)
    for dates in available.values():
        days.update(dates)
    checks,range_=session_checks(raw,adj,delivery,days,cutoff,latest,available)
    report.update({'sessions':checks,'eq_count_range':range_})
    global_blocks=[]
    if not all(schema.values()):
        global_blocks.append('At least one staged equity schema differs from the frozen source.')
    for name,result in overlap.items():
        if any(result[k] for k in ('changed_rows','missing_in_stage','new_historical_keys')):
            global_blocks.append(f'Frozen history did not match the staged {name} on the overlap.')
    for name,item in report['indexes'].items():
        if not item['ok']:
            global_blocks.append(f'Index overlap failed for {name}.')
    for table,name in ((raw,'raw'),(adj,'adjusted'),(delivery,'delivery')):
        # Stored partitions may be ordered by symbol. Check strict time within each instrument.
        regressions=table.groupby(['symbol','series'],sort=False).date.diff().le(pd.Timedelta(0))
        if regressions.any() or table.date.isna().any():
            global_blocks.append(f'{name} has non-increasing instrument dates or a null date.')
    report['global_blocks']=global_blocks
    report['acceptable_prefix']=[entry['date'] for entry in checks if entry['status']=='session_inputs_match'] if not global_blocks else []
    return report
