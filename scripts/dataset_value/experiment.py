"""Reproduce T1 and screen fixed, point-in-time feature groups without touching serving."""
import argparse
import atexit
import os
import resource
from threading import Thread
from time import sleep
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.ranking_experiment import choose_count, fit_lgb, prepare, thin
from src.evaluation.walk_forward import (
    HORIZON, REALIZED, TARGET, expanding_folds, json_safe,
)

OUT = Path('results/dataset_experiments')
CACHE = Path('/tmp/stockreason-dataset-value')


def write_json(path, obj):
    with path.open('x') as stream:
        json.dump(json_safe(obj), stream, indent=2, allow_nan=False)
        stream.write('\n')


def load_prepared():
    return pd.read_parquet(CACHE / 'panel.parquet'), json.loads((CACHE / 'features.json').read_text())


def benchmark_returns(repo, dates):
    prices = pd.read_parquet(repo/'data/external/sector_indices/NIFTY_50.parquet')['Close'].reindex(dates)
    return prices.shift(-HORIZON)/prices-1


def basket_table(scored, score_col, schedule, benchmark, *, complete=True):
    rows = []
    for day, group in scored.loc[scored.date.isin(schedule)].groupby('date', sort=True):
        ranked = group.loc[group[score_col].notna()].sort_values([score_col,'symbol'])
        if len(ranked) < 10 or ranked[score_col].nunique() < 2:
            continue
        outcomes = ranked[TARGET].to_numpy()
        n = len(outcomes)//10
        random_outcomes = ranked.sort_values('symbol')[TARGET].to_numpy()
        draw = np.random.default_rng(42+day.toordinal()).permutation(len(outcomes))
        median = np.nanmedian(outcomes) if np.isfinite(outcomes).any() else np.nan
        market = benchmark.get(day, np.nan)
        selected = {
            'strategy': (outcomes[-n:], outcomes[:n]),
            'random_equal_weight': (random_outcomes[draw[:n]], random_outcomes[draw[n:2*n]]),
        }
        row = {'date': day.date().isoformat(), 'basket_size': n, 'count': len(ranked),
               'median_return': median, 'nifty_return': market}
        for name, (long, short) in selected.items():
            one = long.mean() if complete else (np.nanmean(long) if np.isfinite(long).any() else np.nan)
            two = short.mean() if complete else (np.nanmean(short) if np.isfinite(short).any() else np.nan)
            prefix = '' if name == 'strategy' else 'random_'
            row[prefix+'top_return'] = one
            row[prefix+'bottom_return'] = two
            row[name] = {
                'beat_universe_median': bool(one > median) if np.isfinite(one) and np.isfinite(median) else None,
                'beat_nifty_50': bool(one > market) if np.isfinite(one) and np.isfinite(market) else None,
                'long_short_positive': bool(one > two) if np.isfinite(one) and np.isfinite(two) else None,
                'spread': float(one-two) if np.isfinite(one) and np.isfinite(two) else None,
                'observed_long': int(np.isfinite(long).sum()), 'observed_short': int(np.isfinite(short).sum()),
            }
        rows.append(row)
    summary = {}
    for key in ('strategy', 'random_equal_weight'):
        summary[key] = {}
        for name in ('beat_universe_median','beat_nifty_50','long_short_positive'):
            values = [r[key][name] for r in rows if r[key][name] is not None]
            summary[key][name] = {'wins': sum(values), 'periods': len(values),
                                  'win_rate': float(np.mean(values)) if values else None}
    return {**summary, 'return_type': 'nominal close-to-close, complete selected legs only' if complete else 'nominal close-to-close, observed members only after formation; missing outcomes never zero-filled',
            'random_baseline': 'one uniform equal-weight top and disjoint bottom decile per date, seed 42 plus date ordinal',
            'periods': rows}


def measurement(frame, score, schedule):
    pair = frame.loc[frame[TARGET].notna() & frame[score].notna(), ['date',TARGET,score]].copy()
    weights = pair.groupby('date')[[TARGET,score]].rank()
    weights['date'] = pair.date
    ic = weights.groupby('date')[[TARGET,score]].corr().xs(TARGET, level=1)[score]
    selected = frame.loc[frame[score].notna(), ['date','symbol',TARGET,score]].sort_values(['date',score,'symbol'])
    group = selected.groupby('date')
    rank = group.cumcount()
    n = group[score].transform('size')//10
    top = selected.loc[rank >= group[score].transform('size')-n].groupby('date')[TARGET].mean()
    bottom = selected.loc[rank < n].groupby('date')[TARGET].mean()
    return pd.DataFrame({'ic': ic, 'spread': top-bottom, 'nonoverlap': ic.where(ic.index.isin(schedule))})


def baseline(repo):
    CACHE.mkdir(exist_ok=True)
    if (CACHE/'features.json').exists():
        df, features = load_prepared()
        dates = pd.DatetimeIndex(df.date.unique()).sort_values()
    else:
        df, dates, core, extra = prepare(repo)
        features = core+extra
        df = df.drop(columns=[c for c in df if c not in features+[TARGET,REALIZED,'date','symbol','liquid','close','execution_return']])
        df.to_parquet(CACHE/'panel.parquet', index=False)
        (CACHE/'features.json').write_text(json.dumps(features))
    schedule = set(dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    market = benchmark_returns(repo, dates)
    grid = dates[::10]
    count_cache = {}
    records, baskets, metrics = [], [], {}
    for fold in expanding_folds(df, dates):
        test = df.loc[fold.test, ['date','symbol','liquid',TARGET,REALIZED,'execution_return']].copy()
        for cohort in ('full','liquid'):
            mask = fold.train if cohort == 'full' else fold.train & df.liquid.to_numpy()
            train = df.loc[mask, ['date',TARGET,REALIZED,*features]].copy()
            train['rank_target'] = train.groupby('date')[TARGET].rank(pct=True)-0.5
            count = choose_count(train,dates,features,'rank_target',fold.year,grid,count_cache,cohort)
            fit = thin(train,grid,'rank_target')
            model = fit_lgb(fit,features,'rank_target',count)
            del train,fit
            selected = fold.test if cohort=='full' else fold.test & df.liquid.to_numpy()
            test.loc[df.index[selected],f"score_{cohort}"] = model.predict(df.loc[selected,features], num_threads=4)
            metrics.setdefault(cohort, {})[str(fold.year)] = {'trees':count}
            print(f'baseline {fold.year} {cohort}: {count} trees',flush=True)
        records.append(test)
        gc.collect()
    del df
    all_scores = pd.concat(records, ignore_index=True)
    all_scores.to_parquet(OUT/'baseline_scores.parquet',index=False)
    for cohort in ('full','liquid'):
        scored = all_scores if cohort=='full' else all_scores.loc[all_scores.liquid]
        daily = measurement(scored, f"score_{cohort}", schedule)
        daily.to_parquet(OUT/f'baseline_{cohort}_daily.parquet')
        smooth = daily.groupby(daily.index.year).mean()
        for year, row in smooth.iterrows():
            metrics[cohort][str(year)].update(row.to_dict())
        metrics[cohort]['overall'] = daily.mean().to_dict()
        write_json(OUT/f'baseline_{cohort}_basket.json',basket_table(scored,f"score_{cohort}",schedule,market))
    write_json(OUT/'baseline.json',metrics)


def rss_bytes():
    unit = 1 if sys.platform == 'darwin' else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit


def enforce_memory():
    while True:
        peak = rss_bytes()
        if peak > 9 * 10**9:
            print(f'Memory guard stopped the run at {peak:,} peak RSS bytes',flush=True)
            os._exit(3)
        sleep(.2)


if __name__ == '__main__':
    atexit.register(lambda: print(f'Peak RSS bytes: {rss_bytes()}'))
    Thread(target=enforce_memory,daemon=True).start()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['baseline'])
    args = parser.parse_args()
    baseline(Path.cwd())
