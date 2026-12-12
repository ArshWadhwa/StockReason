"""Paired early screen and one frozen late comparison."""
import argparse
import gc
import json
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd

from scripts.dataset_value.experiment import (
    CACHE, OUT, HORIZON, REALIZED, TARGET, basket_table, benchmark_returns, enforce_memory,
    expanding_folds, fit_lgb, load_prepared, measurement, rss_bytes, write_json,
)
from src.evaluation.ranking_experiment import PARAMS

GROUPS = {'A-adjusted':'adjusted_label','C-quarterly':'quarter_','F-style':'style_','G-micro':'micro_'}


def shuffle_within_date(frame, fields):
    """Permute each cross-section independently while retaining its missingness."""
    rng = np.random.default_rng(1729)
    cohort = frame.groupby('date',sort=False).indices
    result = frame[fields].to_numpy(copy=True)
    for positions in cohort.values():
        for col in range(len(fields)):
            available = positions[np.isfinite(result[positions,col])]
            result[available,col] = rng.permutation(result[available,col])
    return pd.DataFrame(result,index=frame.index,columns=fields)


def interval(delta):
    rng = np.random.default_rng(910)
    sums = np.zeros(2000)
    denominator = 0
    clean = delta.dropna()
    for _, year in clean.groupby(clean.index.year):
        v = year.to_numpy()
        n = len(v)
        width = min(21,n)
        nblocks = (n+width-1)//width
        starts = rng.integers(0,n-width+1,size=(2000,nblocks))
        samples = v[(starts[:,:,None]+np.arange(width)).reshape(2000,-1)[:,:n]]
        sums += samples.sum(axis=1)
        denominator += n
    return list(np.quantile(sums/denominator,[.025,.975])) if denominator else [None,None]


def compare(base, variant):
    delta = variant.ic-base.ic
    return {'ic':variant.ic.mean(),'nonoverlap_ic':variant.nonoverlap.mean(),'decile_spread':variant.spread.mean(),
            'paired_delta':delta.mean(),'paired_ci95':interval(delta),'paired_days':int(delta.notna().sum()),
            'annual_delta':{str(y):v.mean() for y,v in delta.groupby(delta.index.year)},
            'annual_ic':{str(y):v.mean() for y,v in variant.ic.groupby(variant.index.year)}}


def score_group(df, available, features, name, dates, trees, years, seed, control=False):
    label_only = name=='A-adjusted'
    maskdates = df.date.isin(dates[::10]).to_numpy()
    records, fit_log = [], []
    for fold in expanding_folds(df,dates,years):
        for cohort in ('full','liquid'):
            eligible = df.liquid.to_numpy() if cohort=='liquid' else np.ones(len(df),dtype=bool)
            trainmask = fold.train & eligible & maskdates
            testmask = fold.test & eligible
            xs = df.loc[trainmask,['date',TARGET,*features]].copy()
            x_test = df.loc[testmask,['date','symbol',TARGET,'execution_return',*features]].copy()
            used = features.copy()
            if label_only:
                comparable = available.loc[xs.index,'adjusted_label']
                xs = xs.loc[comparable.notna()].copy()
                if xs.empty:
                    raise ValueError('No same-ISIN adjusted labels for training')
                outcome = comparable.loc[xs.index]
                if control:
                    bump = xs.assign(bump=outcome-xs[TARGET])
                    outcome = xs[TARGET]+shuffle_within_date(bump,['bump']).bump
                xs['rank_target'] = outcome.groupby(xs.date).rank(pct=True)-.5
            else:
                extra = list(available)
                xs = xs.join(available.loc[xs.index])
                x_test = x_test.join(available.loc[x_test.index])
                if control:
                    xs[extra] = shuffle_within_date(xs,extra)
                    x_test[extra] = shuffle_within_date(x_test,extra)
                used += extra
                xs['rank_target'] = xs.groupby('date')[TARGET].rank(pct=True)-.5
                x_test['group_covered'] = available.loc[x_test.index,extra].notna().any(axis=1)
            count = trees[cohort][str(fold.year)]['trees']
            old = PARAMS['seed']
            PARAMS['seed'] = seed
            try:
                fitted = fit_lgb(xs,used,'rank_target',count)
            finally:
                PARAMS['seed'] = old
            fit_rows = len(xs)
            splits = fitted.feature_importance(importance_type='split')[len(features):]
            score = fitted.predict(x_test[used], num_threads=4)
            result = x_test[['date','symbol',TARGET,'execution_return']].assign(score=score,cohort=cohort)
            if label_only:
                result['adjusted_label'] = available.loc[result.index,'adjusted_label']
                if not control and seed==42:
                    # Matched-fit nominal control removes differences from dropping unverified adjusted labels.
                    xs['rank_target'] = xs.groupby('date')[TARGET].rank(pct=True)-.5
                    matched = fit_lgb(xs,used,'rank_target',count)
                    result['matched_nominal_score'] = matched.predict(x_test[used],num_threads=4)
                    fit_log.append((fold.year,cohort,len(xs),count,'matched_nominal_fit'))
            else:
                result['group_covered'] = x_test.group_covered
            del xs,x_test,fitted
            records.append(result)
            candidate_splits = dict(zip(used[len(features):],splits.tolist()))
            fit_log.append((fold.year,cohort,fit_rows,count,'shuffled' if control else 'candidate',candidate_splits))
            print(f'{name} {fold.year} {cohort} seed={seed} shuffled={control}',flush=True)
            gc.collect()
    return pd.concat(records,ignore_index=True),fit_log


def run(phase):
    if phase=='late':
        early = json.loads((OUT/'early_selection.json').read_text())
        selection = early['chosen']
        if selection is None:
            write_json(OUT/'late_selection.json',{'status':'not_run','reason':'no eligible early candidate'})
            return
    else:
        selection = None
    df, features = load_prepared()
    dates = pd.DatetimeIndex(sorted(df.date.unique()))
    market = benchmark_returns(Path.cwd(),dates)
    schedule = set(dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    trees = json.loads((OUT/'baseline.json').read_text())
    base = {c:pd.read_parquet(OUT/f'baseline_{c}_daily.parquet') for c in ('full','liquid')}
    baseline_scores=pd.read_parquet(OUT/'baseline_scores.parquet',columns=['date','symbol','score_full','score_liquid'])
    baseline_scores = baseline_scores.set_index(['date','symbol'])
    years = [2020,2021,2022,2023] if phase=='early' else [2024,2025,2026]
    result = {}
    candidates = pd.read_parquet(CACHE/'candidate_features.parquet')
    candidates = candidates.set_index(['date','symbol']).reindex(pd.MultiIndex.from_frame(df[['date','symbol']]))
    candidates.index = df.index
    for name,prefix in GROUPS.items():
        if selection and name!=selection:
            continue
        cols = [c for c in candidates if c.startswith(prefix) and candidates[c].notna().any()]
        if not cols:
            result[name] = {'status':'not_run','reason':'No eligible feature values'}
            continue
        result[name] = {'status':'tested','feature_columns':cols,'variants':{}}
        configurations = [(42,False),(42,True)] if phase=='early' else [(42,False),(42,True),(137,False),(271,False)]
        for seed,control in configurations:
            tag = f'{name}_{phase}_{seed}'+('_shuffled' if control else '')
            vals, fit_log = score_group(df,candidates[cols],features,name,dates,trees,years,seed,control)
            reports = {'fits':fit_log}
            for cohort in ('full','liquid'):
                scored = vals.loc[vals.cohort.eq(cohort)]
                daily = measurement(scored,'score',schedule)
                daily.to_parquet(OUT/f'{tag}_{cohort}_daily.parquet')
                reports[cohort] = compare(base[cohort].reindex(daily.index),daily)
                write_json(OUT/f'{tag}_{cohort}_basket.json',basket_table(scored,'score',schedule,market,complete=False))
                if 'group_covered' in scored:
                    matched = scored.loc[scored.group_covered].copy()
                    if len(matched):
                        matched['base'] = baseline_scores[f'score_{cohort}'].reindex(pd.MultiIndex.from_frame(matched[['date','symbol']])).to_numpy()
                        reports[cohort]['covered_rows'] = len(matched)
                        reports[cohort]['covered_delta'] = compare(measurement(matched,'base',schedule),measurement(matched,'score',schedule))
                if 'adjusted_label' in scored:
                    alternate = scored.loc[scored.adjusted_label.notna()].drop(columns=TARGET).rename(columns={'adjusted_label':TARGET})
                    reports[cohort]['adjusted_label_rows'] = len(alternate)
                    reports[cohort]['adjusted_label_ic'] = measurement(alternate,'score',schedule).ic.mean()
                    if 'matched_nominal_score' in alternate:
                        reports[cohort]['matched_nominal_adjusted_ic'] = measurement(alternate,'matched_nominal_score',schedule).ic.mean()
                        reports[cohort]['matched_nominal_original_ic'] = measurement(scored,'matched_nominal_score',schedule).ic.mean()
            result[name]['variants'][('control' if control else str(seed))] = reports
            write_json(OUT/f'{tag}.json',reports)
    if phase=='early':
        eligible={}
        for name,r in result.items():
            if r['status']!='tested':
                continue
            v=r['variants']
            if v['42']['liquid']['paired_delta'] >= 0 and all(abs(v['control'][c]['paired_delta'])<=.002 for c in ('full','liquid')):
                eligible[name]=v['42']['full']['paired_delta']
        write_json(OUT/'early_selection.json',{'chosen':max(eligible,key=eligible.get) if eligible else None,
                                               'eligible':eligible,'results':result})
    else:
        write_json(OUT/'late_selection.json',{'chosen':selection,'results':result})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=['early','late'])
    Thread(target=enforce_memory, daemon=True).start()
    try:
        run(cli.parse_args().phase)
    finally:
        print(f'Peak RSS bytes: {rss_bytes()}',flush=True)
