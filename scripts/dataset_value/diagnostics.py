"""Offline data-quality and descriptive tests for the unused vendor datasets."""
import argparse
from pathlib import Path
from threading import Thread

import duckdb
import numpy as np
import pandas as pd

from scripts.dataset_value.experiment import (
    CACHE, HORIZON, OUT, TARGET, basket_table, benchmark_returns, enforce_memory,
    measurement, rss_bytes, write_json,
)
from scripts.dataset_value.inventory import E, I, Q, source


def vendor_frames(path, columns=None):
    return pd.concat((pd.read_parquet(p,columns=columns) for p in sorted(I.glob(path))),ignore_index=True)


def return_checks(price):
    group = price.groupby('symbol',sort=False,observed=True)
    out = {}
    key = price['isin'].notna() & price['isin'].ne('')
    for h in (21,63,126):
        panel = price[f'ret_{h}d']
        values = {}
        same = key & price['isin'].eq(group['isin'].shift(h))
        for field in ('close','raw_close','adj_close'):
            recomputed = (price[field]/group[field].shift(h)-1).where(same)
            diff=(recomputed-panel).abs().replace(np.inf,np.nan).dropna()
            values[field]={'comparable':len(diff),'absolute_gap_over_1e-5':int(diff.gt(1e-5).sum()),
                           'mean_absolute_gap':diff.mean()}
        changed=group.adj_factor_cumulative.shift(h).ne(price.adj_factor_cumulative)
        values['adjusted_at_vendor_factor_change'] = {
            'comparable':int((changed & recomputed.notna() & panel.notna()).sum()),
            'absolute_gap_over_1e-5':int((changed & recomputed.sub(panel).abs().gt(1e-5)).sum())}
        out[str(h)]=values
    return out


def actions(price):
    cols=['symbol','isin','ex_date','type']
    raw=vendor_frames('actions/nse_*.parquet',cols).dropna(subset=['ex_date']).drop_duplicates()
    raw['ex_date']=pd.to_datetime(raw.ex_date)
    with_isin={k:g.sort_values('ex_date') for k,g in raw.loc[raw['isin'].notna()].groupby('isin')}
    without_isin={k:g.sort_values('ex_date') for k,g in raw.loc[raw['isin'].isna()].groupby('symbol')}
    extreme=price.loc[price.nominal.ge(1)|price.nominal.le(-.5),
                      ['date','symbol','isin','nominal','realized','adj_close']].copy()
    candidate=pd.read_parquet(CACHE/'candidate_features.parquet',columns=['date','symbol','adjusted_label'])
    extreme=extreme.merge(candidate,on=['date','symbol'],how='left',validate='one_to_one')
    active={'split','bonus','demerger','rights'}
    labels=[]
    for row in extreme.itertuples(index=False):
        events=set()
        for table in (with_isin.get(row.isin),without_isin.get(row.symbol)):
            if table is not None:
                days=table.ex_date.searchsorted([row.date,row.realized],side='right')
                events.update(table.type.iloc[days[0]:days[1]])
        material=events & active
        labels.append(('|'.join(sorted(events)),'+'.join(sorted(material)) or 'no_structural_action_matched'))
    extreme[['matched_types','classification']]=pd.DataFrame(labels,index=extreme.index)
    extreme=extreme.drop(columns='adj_close')
    extreme['adjusted_status']=np.select([extreme.adjusted_label.isna(),extreme.adjusted_label.ge(1)|extreme.adjusted_label.le(-.5)],
                                          ['unverified','still_extreme'],default='below_nominal_threshold')
    path=Path('data/derived/canonical_nominal_extremes.parquet')
    extreme.to_parquet(path,index=False)
    write_json(path.with_suffix('.provenance.json'),{
        'source_manifest':'results/dataset_experiments/protected.sha256',
        'sources':['data/processed/canonical_panel.parquet','data/indian-markets/actions/nse_*.parquet',
                   'data/indian-markets/prices_adjusted/nse_*.parquet'],
        'computation':'Classify nominal 21-session returns >=1 or <=-0.5 by matching ex-date in (date, realized] and ISIN. Exact ticker is a fallback only for actions lacking an ISIN. A match is evidence of an action, not proof of attribution.',
        'script':'scripts/dataset_value/diagnostics.py',
    })
    return {'total':len(extreme),'up':int(extreme.nominal.ge(1).sum()),'down':int(extreme.nominal.le(-.5).sum()),
            'classification_by_adjusted_status':extreme.groupby(['classification','adjusted_status']).size().unstack(fill_value=0).to_dict(orient='index')}


def metrics_quality(price):
    vendor=vendor_frames('metrics/nse_2025.parquet')
    vendor['date']=pd.to_datetime(vendor.date)
    fields=['ret_252d','ret_ytd','pct_off_52w_high','pct_off_52w_low','avg_turnover_20d']
    group=price.groupby('symbol',observed=True,sort=False)
    close=price.adj_close
    positive=price['isin'].notna() & price['isin'].ne('')
    first=price.date.dt.year.ne(group.date.shift().dt.year)
    anchor=group.adj_close.shift().where(first).groupby([price.symbol,price.date.dt.year],observed=True).transform('first')
    calc=price[['date','symbol']].assign(
        ret_252d=(close/group.adj_close.shift(252)-1).where(positive & price['isin'].eq(group['isin'].shift(252))),
        ret_ytd=close/anchor-1,
        pct_off_52w_high=close/group.adj_close.transform(lambda v:v.rolling(252,min_periods=252).max())-1,
        pct_off_52w_low=close/group.adj_close.transform(lambda v:v.rolling(252,min_periods=252).min())-1,
        avg_turnover_20d=group.turnover.transform(lambda v:v.rolling(20,min_periods=20).mean()),
    )
    matched=calc.loc[calc.date.dt.year.eq(2025)].merge(vendor[['date','symbol',*fields]],on=['date','symbol'],suffixes=('_calc','_vendor'),validate='one_to_one')
    out={'scope':'canonical rows matched to NSE vendor metrics in 2025','rows':len(matched)}
    for col in fields:
        lhs,rhs=matched[f'{col}_calc'],matched[f'{col}_vendor']
        both=lhs.notna() & rhs.notna()
        out[col]={'comparable':int(both.sum()),'match_at_rtol_1e-5_atol_1e-5':int(np.isclose(lhs[both],rhs[both],rtol=1e-5,atol=1e-5).sum())}
    return out


def membership_and_attrition(price,scores):
    dates=pd.DatetimeIndex(price.date.unique()).sort_values()
    vendor=pd.read_parquet(I/'universe/nse_liquid.parquet')
    vendor=vendor.loc[vendor['rank'].le(400)].copy()
    vendor[['rebalance_date','valid_to']]=vendor[['rebalance_date','valid_to']].apply(pd.to_datetime)
    grid=dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON]
    market=benchmark_returns(Path.cwd(),dates)
    actual={day:set(g.symbol) for day,g in scores.loc[scores.liquid].groupby('date')}
    overlap=[]
    for rebalance,g in vendor.groupby('rebalance_date'):
        for day in dates[(dates>=rebalance)&(dates<=g.valid_to.max())]:
            if day in actual:
                s=set(g.loc[g.valid_to.ge(day),'symbol'])
                a=actual[day]
                overlap.append((day,len(a),len(s),len(a&s),len(a|s)))
    comp=pd.DataFrame(overlap,columns=['date','panel','vendor','intersection','union'])
    history=pd.read_parquet(I/'symbol_history/nse.parquet')
    last=price.groupby('symbol',observed=True).date.max()
    early=last.index[last.lt(dates.max()-pd.Timedelta(days=60))]
    end=price.loc[price.symbol.isin(early)&price.nominal.notna()].groupby('symbol',observed=True).tail(1)
    outcomes={}
    for cohort,frame in [('full',scores),('liquid',scores.loc[scores.liquid])]:
        clean=frame.loc[~frame.symbol.isin(early)]
        name=f'score_{cohort}'
        b=basket_table(clean,name,set(grid),market,complete=False)
        outcomes[cohort]={'before_ic':measurement(frame,name,set(grid)).ic.mean(),
                          'after_ic':measurement(clean,name,set(grid)).ic.mean(),
                          'after_basket':b['strategy'],'after_random_basket':b['random_equal_weight']}
    return {'vendor_comparison_days':len(comp),'vendor_mean_size':comp.vendor.mean(),'panel_mean_size':comp.panel.mean(),
            'mean_intersection':comp.intersection.mean(),'mean_jaccard':(comp.intersection/comp.union).mean(),
            'isin_multiple_tickers':int(history.groupby('isin').symbol.nunique().gt(1).sum()),
            'inactivity_definition':'Last canonical bar more than 60 calendar days before panel end. Ex-post sensitivity only.',
            'inactive_symbols':len(early),'inactive_by_last_bar_year':last.loc[early].dt.year.value_counts().sort_index().to_dict(),
            'inactive_last_labeled_count':len(end),'last_labeled_return_median':end.nominal.median(),
            'last_labeled_return_mean':end.nominal.mean(),'sensitivity':outcomes}


def next_open_index(values,opens):
    return opens.searchsorted(values,side='right')


def event_categories(series):
    categories={
        'results':r'financial result|audited result',
        'dividend':r'dividend',
        'buyback':r'buy.?back',
        'orders':r'award|order received|bagging',
        'board':r'board meeting',
        'pledge_insider':r'pledge|insider|encumbrance',
    }
    return pd.DataFrame({k:series.str.contains(v,case=False,na=False,regex=True) for k,v in categories.items()})


def events(price):
    events=pd.read_parquet(E)
    days=pd.DatetimeIndex(price.date.unique()).sort_values()
    opens=days+pd.Timedelta(hours=9,minutes=15)
    ts=events.dissemination_ts
    local=next_open_index(ts,opens)
    utc=next_open_index(ts+pd.Timedelta(hours=5,minutes=30),opens)
    stable=ts.notna() & (local==utc) & (local+HORIZON<len(days))
    flag=events.flag_checked_at
    quality={'rows':len(events),'non_null_dissemination':int(ts.notna().sum()),
             'disagree_on_next_open':int((ts.notna() & (local!=utc)).sum()),
             'eligible_timing_before_identity':int(stable.sum()),
             'broadcast_after_dissemination':int(events.broadcast_ts.gt(ts).sum()),
             'flag_check_after_dissemination':int(flag.gt(ts).sum()),
             'ai_summary_nonnull':int(events.ai_summary.notna().sum()),'ai_reader_nonnull':int(events.ai_reader.notna().sum())}
    sample=events.loc[stable,['isin','category']].assign(entry=days[local[stable]],exit=days[local[stable]+HORIZON])
    equity=price.dropna(subset=['isin','open','adj_factor_cumulative']).copy()
    equity=equity.loc[~equity.duplicated(['date','isin'],keep=False)]
    opening=(equity.open*equity.adj_factor_cumulative).set_axis(pd.MultiIndex.from_frame(equity[['date','isin']]))
    for leg in ('entry','exit'):
        sample[f'{leg}_eq']=opening.reindex(pd.MultiIndex.from_frame(sample[[leg,'isin']])).to_numpy()
    index=pd.read_parquet('data/external/sector_indices/NIFTY_50.parquet').Open
    sample['excess']=sample.exit_eq/sample.entry_eq-sample.exit.map(index)/sample.entry.map(index)
    mapped=sample.dropna(subset=['excess'])
    category=event_categories(mapped.category)
    quality['events_with_verified_prices']=len(mapped)
    quality['windows']={}
    for key in category:
        sub=mapped.loc[category[key]].drop_duplicates(['isin','entry'])
        quality['windows'][key]={'windows':len(sub),'isins':sub['isin'].nunique(),'mean_excess':sub.excess.mean(),
                                 'median_excess':sub.excess.median(),'positive_share':sub.excess.gt(0).mean()}
    return quality


def tabular_checks(db):
    panel=source('data/processed/canonical_panel.parquet')
    delivery=source(I/'delivery/nse/year=*/*.parquet')
    raw_nse=source(I/'nse/year=*/*.parquet')
    raw_bse=source(I/'bse/year=*/*.parquet')
    nse_hist=source(I/'symbol_history/nse.parquet')
    sample='''
       with days as (select max(date) as date from PANEL where year(date)>=2020 group by year(date))
       select p.* from PANEL p join days d using (date)
    '''.replace('PANEL',panel)
    columns={v[0] for v in db.execute(f'describe select * from {panel}').fetchall()}
    ds={}
    for col in ('delivery_pct','delivery_qty','volume'):
        if col not in columns:
            continue
        row=db.execute(f'''select count(*), count(d.symbol), count(*) filter(where p.{col} is not null and d.{col} is not null),
          count(*) filter(where abs(p.{col}-d.{col})>0.00001),
          count(*) filter(where abs(p.{col}*100-d.{col})>0.00001)
          from ({sample}) p left join {delivery} d on p.date=d.date and p.symbol=d.symbol and p.series=d.series''').fetchone()
        ds[col]=dict(zip(('sampled','matched_keys','both_known','raw_mismatch','after_times_100_mismatch'),row))
    same=db.execute(f'''with a as (select date,isin,any_value(close) close from {raw_nse}
        where date in (select distinct date from ({sample})) and isin is not null group by date,isin having count(*)=1),
        b as (select date,isin,any_value(close) close from {raw_bse}
        where date in (select distinct date from ({sample})) and isin is not null group by date,isin having count(*)=1)
        select count(*), count(*) filter(where abs(a.close/b.close-1)>.01), median(abs(a.close/b.close-1))
        from a join b using(date,isin) where a.close>0 and b.close>0''').fetchone()
    only=db.execute(f'''select count(distinct isin) from {raw_bse}
      where isin is not null and isin not in (select distinct isin from {nse_hist} where isin is not null)''').fetchone()[0]
    idx=source('data/external/sector_indices/sector_more_2015_2026/dataset/NIFTY.csv')
    indexes=db.execute(f'select index_name, count(*) from {idx} group by index_name order by index_name').fetchall()
    return {'delivery':ds,'cross_exchange':dict(zip(('paired_quotes','abs_price_gap_over_1pct','median_absolute_relative_gap'),same)),
            'bse_isins_absent_from_nse_history':only,'index_csv_names':dict(indexes)}


def ownership_and_annual():
    flat=pd.read_csv('data/_flat.csv')
    wide=pd.read_csv('data/_wide.csv')
    delta=pd.read_csv('data/_qoq_delta.csv')
    fields=['promoter_pct','fii_pct','dii_pct','public_pct','total_shares']
    pairs=wide.merge(flat,on=['ticker','period'],suffixes=('_w','_f'))
    match=pd.Series(True,index=pairs.index)
    for f in fields:
        match &= np.isclose(pairs[f+'_w'],pairs[f+'_f'],atol=1e-9,rtol=1e-9,equal_nan=True)
    joint=wide.merge(delta,on=['ticker','period'],suffixes=('_w','_d'),validate='one_to_one')
    own={'wide_rows':len(wide),'wide_rows_matching_any_flat_version_on_common_measures':len(pairs.loc[match,['ticker','period']].drop_duplicates()),
         'qoq_rows_joined_wide':len(joint),
         'common_level_mismatches':{f:int((~np.isclose(joint[f+'_w'],joint[f+'_d'],atol=1e-9,rtol=1e-9,equal_nan=True)).sum()) for f in fields}}
    for field in ('promoter','fii','dii'):
        series=joint.sort_values(['ticker','period']).set_index(['ticker','period'])
        for lag in (1,4):
            actual=series[f'{field}_d{lag}q']
            calc=series.groupby(level='ticker')[f'{field}_pct_w'].diff(lag)
            own[f'{field}_d{lag}q_adjacent_row_mismatches']=int((~np.isclose(actual,calc,atol=1e-6,rtol=1e-6,equal_nan=True)).sum())
    annual={}
    for p in sorted(Path('data/external/company_financials/Phddata/downloads').glob('fin_*_wide.csv.gz')):
        d=pd.read_csv(p,low_memory=False)
        notes=d.get('xyear_notes',pd.Series('',index=d.index)).fillna('').astype(str)
        annual[p.name]={'period_types':d.period_type.fillna('(missing)').value_counts().to_dict() if 'period_type' in d else {},
                        'rows_by_end_year':d.fy_end_year.value_counts().sort_index().to_dict() if 'fy_end_year' in d else {},
                        'notes_nonempty':int(notes.ne('').sum()),'notes_marked_by_restatement_fill_regex':int(notes.str.contains(r'restat|back.?fill|fill|later|next',case=False,regex=True).sum())}
    return own,annual


def run(only=None):
    db=duckdb.connect(config={'memory_limit':'950MB','threads':1,'preserve_insertion_order':False,'temp_directory':'/tmp/stockreason-dataset-value-diagnostics'})
    price=pd.read_parquet(CACHE/'prices.parquet').sort_values(['symbol','date']).reset_index(drop=True)
    price['symbol']=price.symbol.astype('category')
    scores=pd.read_parquet(OUT/'baseline_scores.parquet')
    outputs=[('price_returns',lambda:return_checks(price)),('actions',lambda:actions(price)),('vendor_metrics',lambda:metrics_quality(price)),
             ('liquidity_attrition',lambda:membership_and_attrition(price,scores)),('events',lambda:events(price)),
             ('exchange_checks',lambda:tabular_checks(db)),('ownership_annual',ownership_and_annual)]
    for key,execute in outputs:
        if only and key!=only:
            continue
        print(key,flush=True)
        write_json(OUT/f'diagnostic_{key}.json',execute())


if __name__=='__main__':
    Thread(target=enforce_memory,daemon=True).start()
    try:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--only', choices=['price_returns','actions','vendor_metrics','liquidity_attrition','events','exchange_checks','ownership_annual'])
        run(parser.parse_args().only)
    finally:
        print(f'Peak RSS bytes: {rss_bytes()}')
