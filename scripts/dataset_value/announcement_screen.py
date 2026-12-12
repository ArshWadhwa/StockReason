"""Sequential announcement trial against a short-history matched T1."""
import json
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd

from scripts.dataset_value.diagnostics import event_categories, next_open_index
from scripts.dataset_value.experiment import (
    CACHE, HORIZON, OUT, TARGET, basket_table, benchmark_returns, enforce_memory,
    expanding_folds, fit_lgb, load_prepared, measurement, rss_bytes, write_json,
)
from scripts.dataset_value.inventory import E
from scripts.dataset_value.screen import compare, shuffle_within_date

START = pd.Timestamp('2024-02-01')


def announcement_features(events, equity, days):
    opens=days+pd.Timedelta(hours=9,minutes=15)
    local=next_open_index(events.dissemination_ts,opens)
    utc=next_open_index(events.dissemination_ts+pd.Timedelta(hours=5,minutes=30),opens)
    good=events.dissemination_ts.notna() & events['isin'].notna() & (local==utc) & (local<len(days))
    events=events.loc[good,['isin','category']].assign(date=days[local[good]])
    next_day=pd.Series(days[1:],index=days[:-1])
    known=equity.dropna(subset=['isin']).copy()
    known['date']=known.date.map(next_day)
    known=known.dropna(subset=['date'])
    known=known.loc[~known.duplicated(['date','isin'],keep=False)]
    events=events.merge(known,on=['date','isin'],how='inner',validate='many_to_one')
    categories=event_categories(events.category).astype('int32')
    counts=events[['date','isin']].join(categories).assign(total=1).groupby(['isin','date']).sum().reset_index()
    frames=[]
    ids={isin:g.sort_values('date') for isin,g in counts.groupby('isin')}
    for isin, rows in known.loc[known.date.ge(START)].groupby('isin'):
        rows=rows.sort_values('date')
        group=ids.get(isin,counts.iloc[:0])
        news=pd.DatetimeIndex(group.date)
        observed=pd.DatetimeIndex(rows.date)
        end=news.searchsorted(observed,side='right')
        seven=news.searchsorted(observed-pd.Timedelta(days=6))
        thirty=news.searchsorted(observed-pd.Timedelta(days=29))
        fields=group.drop(columns=['date','isin'])
        acc=np.vstack([np.zeros(len(fields.columns)),fields.to_numpy().cumsum(axis=0)])
        out=pd.DataFrame(acc[end]-acc[thirty],columns=[f'event_30d_{c}' for c in fields])
        out['event_7d_total']=acc[end,-1]-acc[seven,-1]
        out['event_results_now']=(acc[end,0]-acc[news.searchsorted(observed),0])>0
        lag=np.full(len(rows),np.nan)
        had=end>0
        lag[had]=np.minimum((observed[had]-news[end[had]-1]).days,90)
        out['event_days_since']=lag
        frames.append(pd.concat([rows[['date','symbol']].reset_index(drop=True),out.astype('float32')],axis=1))
    return pd.concat(frames,ignore_index=True)


def run():
    df, baseline_features=load_prepared()
    days=pd.DatetimeIndex(df.date.unique()).sort_values()
    schedule=set(days[days.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    market=benchmark_returns(Path.cwd(),days)
    tree=json.loads((OUT/'baseline.json').read_text())
    prices=pd.read_parquet(CACHE/'prices.parquet',columns=['date','isin','symbol'])
    events=pd.read_parquet(E,columns=['dissemination_ts','isin','category'])
    extra=announcement_features(events,prices,days).set_index(['date','symbol'])
    del events,prices
    fit_dates=df.date.isin(days[::10]) & df.date.ge(START)
    all_scores={}
    for fold in expanding_folds(df,days,[2025,2026]):
        for cohort in ('full','liquid'):
            eligible=df.liquid.to_numpy() if cohort=='liquid' else np.ones(len(df),dtype=bool)
            train=df.loc[fold.train & fit_dates & eligible,['date','symbol',TARGET,*baseline_features]].copy()
            test=df.loc[fold.test & eligible,['date','symbol',TARGET,*baseline_features]].copy()
            for frame in (train,test):
                aligned=extra.reindex(pd.MultiIndex.from_frame(frame[['date','symbol']]))
                frame[extra.columns]=aligned.to_numpy()
            train['rank_target']=train.groupby('date')[TARGET].rank(pct=True)-.5
            tape=test[['date','symbol',TARGET]].copy()
            for name in ('matched_base','announcements','shuffled'):
                features=baseline_features+list(extra) if name!='matched_base' else baseline_features
                if name=='shuffled':
                    train[extra.columns]=shuffle_within_date(train,list(extra))
                    test[extra.columns]=shuffle_within_date(test,list(extra))
                model=fit_lgb(train,features,'rank_target',tree[cohort][str(fold.year)]['trees'])
                tape[name]=model.predict(test[features],num_threads=4)
                print(f'{fold.year} {cohort} {name}',flush=True)
            all_scores.setdefault(cohort,[]).append(tape)
    results={}
    for cohort, tapes in all_scores.items():
        tape=pd.concat(tapes,ignore_index=True)
        tape.to_parquet(OUT/f'announcements_{cohort}_scores.parquet',index=False)
        metrics={name:measurement(tape,name,schedule) for name in ('matched_base','announcements','shuffled')}
        results[cohort]={name:compare(metrics['matched_base'],m) for name,m in metrics.items()}
        for name in metrics:
            write_json(OUT/f'announcements_{cohort}_{name}_basket.json',basket_table(tape,name,schedule,market,complete=False))
    write_json(OUT/'announcements_forward.json',results)


if __name__=='__main__':
    Thread(target=enforce_memory,daemon=True).start()
    try:
        run()
    finally:
        print(f'Peak RSS bytes: {rss_bytes()}')
