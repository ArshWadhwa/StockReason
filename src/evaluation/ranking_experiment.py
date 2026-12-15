"""Run the ranking audit with local, versioned StockReason inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from src.inference.releases import activate, read_completed_evaluation

from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression

from src.evaluation.walk_forward import (
    HORIZON, REALIZED, TARGET, expanding_folds, json_safe, portfolio_metrics,
    purged_training, score_predictions, simulate_portfolios,
)
from src.features.fundamental import load_and_clean_annual_fundamentals, merge_point_in_time_financials
from src.features.market import add_ranking_features, liquid_universe, load_market_benchmark_indices, point_in_time_vix
from src.features.ownership import load_clean_shareholding_data
from src.features.registry import FAMILY_HIERARCHY
from src.models.baseline import HierarchicalShrinkageBaseline
from src.models.training import CASH_FLOW, normalize_return_features

F0 = FAMILY_HIERARCHY['F0']['features']
F3 = sorted(set(FAMILY_HIERARCHY['F3']['features']) - set(FAMILY_HIERARCHY['F2']['features']))
OWNERSHIP = [
    'promoter_pct', 'promoter_change_qoq', 'promoter_change_yoy', 'fii_pct',
    'fii_change_qoq', 'dii_pct', 'dii_change_qoq', 'institutional_pct',
    'institutional_change_qoq', 'public_pct', 'public_change_qoq', 'smart_money_delta',
]
TREE_CANDIDATES = (24, 48, 80)
PARAMS = dict(
    learning_rate=0.03, max_depth=5, num_leaves=24, min_data_in_leaf=200,
    lambda_l1=0.2, lambda_l2=4.0, feature_fraction=0.7, bagging_fraction=0.8,
    bagging_freq=1, verbosity=-1, num_threads=4, seed=42, force_col_wise=True,
    deterministic=True, max_bin=63,
)


def prepare(repo, annual_filings=None, panel_path=None, nifty_path=None):
    path = Path(panel_path) if panel_path is not None else repo/'data/processed/canonical_panel.parquet'
    available = pq.ParquetFile(path).schema.names
    fields = list(dict.fromkeys(
        FAMILY_HIERARCHY['F6']['features'] + [
            'date', 'symbol', 'series', 'turnover', 'prev_close', REALIZED, TARGET,
            'target_price_21d', 'is_nominal_target_valid_21d',
        ]
    ))
    df = pd.read_parquet(path, columns=[field for field in fields if field in available])
    print('Canonical loaded', flush=True)
    df['symbol'] = df.symbol.astype('category')
    df['series'] = df.series.astype('category')
    df.loc[~df.is_nominal_target_valid_21d, TARGET] = np.nan
    dates = pd.DatetimeIndex(df.date.unique()).sort_values()
    market_directory = repo/'data/external/sector_indices'
    market = load_market_benchmark_indices(str(market_directory))
    if market.empty:
        raise ValueError("The exchange-day market history is unavailable")
    market['date'] = market.date.astype(df.date.dtype)
    df['india_vix_level'] = point_in_time_vix(df.date, market)
    daily_market = market.set_index('date')
    for feature in ('india_vix_change_5d','nifty50_ret_1d','nifty50_ret_5d','nifty50_ret_21d','nifty50_vol_20d'):
        df[feature] = df.date.map(daily_market[feature])
    df['excess_ret_market_1d'] = df.ret_1d - df.nifty50_ret_1d
    df['excess_ret_market_21d'] = df.ret_21d - df.nifty50_ret_21d
    if df.groupby('date').india_vix_level.nunique().gt(1).any():
        raise ValueError("Market-wide VIX features vary across symbols on the same date")
    expected = df.date.map(pd.Series(dates[HORIZON:], index=dates[:-HORIZON]))
    if df.duplicated(['date', 'symbol']).any() or (df[TARGET].notna() & expected.ne(df[REALIZED])).any():
        raise ValueError('Canonical labels fail the unique-key or exchange-calendar audit')
    # Rebuild ownership from evidenced dates. The old merge can contain inferred dates.
    filings = load_clean_shareholding_data(str(repo/'data/_flat.csv'))
    df = df.drop(columns=OWNERSHIP, errors='ignore').sort_values(['date', 'symbol'])
    if not filings.empty:
        filings = filings.loc[filings.symbol.isin(df.symbol.cat.categories)].copy()
        filings['symbol'] = filings.symbol.astype(df.symbol.dtype)
        filings['publication_date'] = filings.publication_date.astype(df.date.dtype)
        filings = filings.dropna(subset=['symbol']).sort_values('publication_date', kind='stable')
        df = pd.merge_asof(
            df, filings[['symbol','publication_date',*OWNERSHIP]],
            by='symbol', left_on='date', right_on='publication_date', tolerance=pd.Timedelta(days=120),
        )
        assert df.publication_date.dropna().le(df.loc[df.publication_date.notna(), 'date']).all()
    # Without vintage filings with verified timestamps, annual-derived fields are unavailable.
    if annual_filings is not None:
        annual = load_and_clean_annual_fundamentals(str(annual_filings))
        if annual.empty:
            raise ValueError("The supplied annual source has no verified original filing versions")
        df = merge_point_in_time_financials(df, annual)
        df["symbol"] = df.symbol.astype("category")


    raw_parts = []
    acc_2026 = repo/'data/refresh/accepted/20261212T141208Z-7c99a61c/sources/prices_adjusted/nse_2026.parquet'
    for p in sorted((repo/'data/indian-markets/prices_adjusted').glob('nse_*.parquet')):
        src_p = acc_2026 if (p.name == 'nse_2026.parquet' and acc_2026.is_file() and panel_path is not None) else p
        raw = pd.read_parquet(src_p, columns=['date','symbol','series','high','low','open','adj_factor_cumulative'])
        raw['date'] = pd.to_datetime(raw.date).astype(df.date.dtype)
        raw = raw.loc[raw.symbol.isin(df.symbol.cat.categories) & raw.series.isin(df.series.cat.categories)].copy()
        raw['adjusted_open'] = (raw.pop('open')*raw.pop('adj_factor_cumulative')).astype('float32')
        raw['symbol'] = raw.symbol.astype(df.symbol.dtype)
        raw['series'] = raw.series.astype(df.series.dtype)
        raw_parts.append(raw.dropna(subset=['symbol','series']))
    raw = pd.concat(raw_parts, ignore_index=True)
    keys = ['date','symbol','series']
    raw = raw.loc[~raw.duplicated(keys, keep=False)]
    df = df.merge(raw, how='left', on=keys, validate='one_to_one')
    del raw, raw_parts
    print('Source joins complete', flush=True)
    df = df.sort_values(['symbol','date']).reset_index(drop=True)
    df = normalize_return_features(df)
    df['liquid'] = liquid_universe(df)
    print('Liquidity mask complete', flush=True)
    df = add_ranking_features(df)
    print('Trailing features complete', flush=True)
    index = pd.read_parquet(repo/'data/external/sector_indices/NIFTY_50.parquet')['Close'].reindex(dates)
    index_forward = index.shift(-HORIZON)/index-1
    df['excess'] = df[TARGET] - df.date.map(index_forward)
    df['vol_excess'] = (df.excess / df.vol_20d.where(df.vol_20d > 0)).clip(-3,3)
    opens = df.set_index(['date','symbol']).adjusted_open
    execution_dates = pd.DataFrame({'entry': pd.Series(dates,index=dates).shift(-1),
                                    'exit': pd.Series(dates,index=dates).shift(-HORIZON-1)})
    entry = opens.reindex(pd.MultiIndex.from_arrays([df.date.map(execution_dates.entry),df.symbol])).to_numpy()
    exit_ = opens.reindex(pd.MultiIndex.from_arrays([df.date.map(execution_dates.exit),df.symbol])).to_numpy()
    df['execution_return'] = np.divide(exit_, entry, out=np.full(len(df),np.nan), where=entry>0)-1
    df = df.drop(columns=['adjusted_open','high','low','prev_close','series','turnover'], errors='ignore')

    clean = [
        c for c in FAMILY_HIERARCHY['F6']['features'] + F3 + list(CASH_FLOW.values())
        if c in df and c not in ('close','macd_diff',*CASH_FLOW) and df[c].notna().any()
    ] + ['macd_pct']
    extra = ['risk_momentum_21','risk_momentum_63','proximity_high_252','atr_pct','beta_60'] + [
        c for c in df if c.startswith('rank_')
    ]
    df = df.sort_values(['date','symbol'], kind='stable').reset_index(drop=True)
    for name in set(F0 + clean + extra):
        df[name] = df[name].astype('float32').replace([np.inf,-np.inf],np.nan)
    return df, dates, clean, extra


def fit_lgb(train, features, target, count, legacy=False):
    params = PARAMS.copy()
    x = train[features]
    y = train[target].to_numpy()
    group = None
    if target == 'relevance':
        params.update(objective='lambdarank', label_gain=list(range(10)))
        group = train.groupby('date', sort=False).size().to_numpy()
        y = y.astype(int)
    else:
        params['objective'] = 'binary' if target=='positive_excess' else 'regression_l1'
    if legacy:
        params.update(max_depth=6, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
                      bagging_freq=0, lambda_l1=0, lambda_l2=0, max_bin=255)
        x = x.fillna(0)
    return lgb.train(params, lgb.Dataset(x, label=y, group=group), num_boost_round=count)


def thin(frame, even_dates, target):
    return frame.loc[frame.date.isin(even_dates) & frame[target].notna()]


def ic_selection(validation, score):
    if not len(validation):
        return -np.inf
    ranked = pd.DataFrame({
        'a': validation.assign(score=score).groupby('date').score.rank(),
        'b': validation.groupby('date')[TARGET].rank(),
        'date': validation.date,
    })
    mr = ranked.groupby('date')[['a','b']].corr().xs('a',level=1)['b'].mean()
    return float(mr) if np.isfinite(mr) else -np.inf


def choose_count(train, sessions, features, target, year, train_dates, cache, universe):
    scores = {count: [] for count in TREE_CANDIDATES}
    # Inner validation uses two prior calendar years, with the same entry/exit embargo.
    last_inner = year-2 if target == 'positive_excess' else year-1
    for inner_year in (last_inner-1, last_inner):
        start, end = pd.Timestamp(inner_year,1,1), pd.Timestamp(inner_year+1,1,1)
        key = (universe, tuple(features), target, inner_year)
        if key not in cache:
            eligible = purged_training(train, start, sessions)
            fit = thin(train.loc[eligible], train_dates, target)
            v = train.loc[train.date.ge(start) & train.date.lt(end) & train[REALIZED].lt(end)]
            v = thin(v, sessions[::7], target)
            model = fit_lgb(fit, features, target, TREE_CANDIDATES[-1])
            candidate_scores = {}
            for count in TREE_CANDIDATES:
                p = model.predict(v[features], num_iteration=count)
                candidate_scores[count] = (
                    -np.mean((p-v[target])**2) if target=='positive_excess'
                    else ic_selection(v,p)
                )
            cache[key] = candidate_scores
        for count in TREE_CANDIDATES:
            scores[count].append(cache[key][count])
    return max(TREE_CANDIDATES,key=lambda count: np.mean(scores[count]))


def set_targets(frame):
    frame = frame.copy()
    frame['log_ret'] = np.log1p(frame[TARGET].where(frame[TARGET] > -1))
    frame['rank_target'] = frame.groupby('date')[TARGET].rank(pct=True)-0.5
    frame['relevance'] = ((frame.rank_target+0.5)*10).clip(0,9).floordiv(1)
    frame['positive_excess'] = frame.excess.gt(0).where(frame.excess.notna()).astype(float)
    return frame


def fit_excess(train, sessions, year, features, train_dates, count):
    start = pd.Timestamp(year-1,7,1)
    fit = thin(train.loc[purged_training(train,start,sessions)],train_dates,'positive_excess')
    calib = train.loc[train.date.ge(start) & train.positive_excess.notna()]
    model = fit_lgb(fit,features,'positive_excess',count)
    raw = model.predict(calib[features])
    calibrator = IsotonicRegression(out_of_bounds='clip').fit(raw,calib.positive_excess)
    return model, calibrator, float(fit.positive_excess.mean())


def fit_catboost(train, sessions, year, features, train_dates, cache):
    scores = {count: [] for count in TREE_CANDIDATES}
    for inner_year in (year-2, year-1):
        key = ('catboost', inner_year)
        if key not in cache:
            start, end = pd.Timestamp(inner_year,1,1), pd.Timestamp(inner_year+1,1,1)
            fit = thin(train.loc[purged_training(train,start,sessions)],train_dates,'log_ret')
            v = thin(train.loc[train.date.ge(start) & train.date.lt(end) & train[REALIZED].lt(end)],
                     sessions[::7],'log_ret')
            model = cat_model(TREE_CANDIDATES[-1]).fit(fit[features],fit.log_ret)
            cache[key] = {
                count: ic_selection(v,model.predict(v[features],ntree_end=count))
                for count in TREE_CANDIDATES
            }
        for count in TREE_CANDIDATES:
            scores[count].append(cache[key][count])
    count = max(TREE_CANDIDATES,key=lambda n: np.mean(scores[n]))
    fit = thin(train,train_dates,'log_ret')
    return cat_model(count).fit(fit[features],fit.log_ret)


def cat_model(count):
    return CatBoostRegressor(
        iterations=count, depth=5, learning_rate=0.03, loss_function='MAE',
        l2_leaf_reg=6, thread_count=4, random_seed=42, border_count=63,
        verbose=False, allow_writing_files=False,
    )


def reliability(frame):
    rows = []
    bins = pd.cut(frame.prob, np.arange(0,1.01,0.1), include_lowest=True)
    for bucket, group in frame.groupby(bins,observed=True):
        rows.append(dict(bin=str(bucket),n=len(group),mean=group.prob.mean(),hit=group.truth.mean()))
    return rows


def verify_artifacts(directory, clean, extra, first_scoring_year):
    """Verify model schemas after serializing and record the artifact identities."""
    snapshot = pd.read_parquet(directory/'features_latest.parquet')
    artifacts = {}
    for path in sorted(directory.iterdir()):
        if path.name not in {
            'lightgbm_21d.txt','catboost_21d.cbm','excess_classifier_21d.txt',
            'features_latest.parquet','excess_calibration_21d.json',
        }:
            continue
        item = {'sha256': sha256(path.read_bytes()).hexdigest()}
        if path.suffix == '.txt':
            model = lgb.Booster(model_file=str(path))
            names = model.feature_name()
            assert names == (clean+extra if path.name.startswith('excess') else clean)
            assert np.isfinite(model.predict(snapshot[names].head(10))).all()
            item.update(features=names, trees=model.num_trees())
        elif path.suffix == '.cbm':
            model = CatBoostRegressor()
            model.load_model(str(path))
            assert list(model.feature_names_) == clean
            assert np.isfinite(model.predict(snapshot[clean].head(10))).all()
            item.update(features=clean, trees=model.tree_count_)
        artifacts[path.name] = item
    if len(artifacts) != 5:
        raise ValueError('Incomplete research model set')
    manifest = dict(
        status='EXPERIMENTAL_NOT_PROMOTED', snapshot_date=str(snapshot.date.max().date()),
        valid_from=f'{first_scoring_year}-01-01',
        price_target='log1p_nominal_return', probability_target='positive_nifty50_excess',
        artifacts=artifacts,
    )
    (directory/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))


def update_model_manifest(directory, run, source=None):
    """Publish performance and checksums from the same completed run."""
    if source is not None and source.is_file():
        release = json.loads(source.read_text())
    else:
        release = {}
    baseline = run['overall']['No-Change Random Walk']
    release['models'] = [dict(
        model_id='no_change_random_walk', algorithm='Statistical zero-return baseline', horizon='21d',
        target='P_{t+21} = P_t', artifact_file=None, status='PRODUCTION_BASELINE_REFERENCE',
        mape=100*baseline['mape'], mae_inr=baseline['mae'], directional_accuracy=100*baseline['accuracy'],
    )]
    latest = max(run['folds'],key=int)
    native = json.loads((directory/'artifact_manifest.json').read_text())['artifacts']
    for model_id, algorithm, artifact, name in (
        ('lightgbm_21d','LightGBM Regressor (L1)','lightgbm_21d.txt','T0 [full]'),
        ('catboost_21d','CatBoost Regressor (MAE)','catboost_21d.cbm','Regularized CatBoost T0 [full]'),
    ):
        result = run['overall'][name]
        release['models'].append(dict(
            model_id=model_id, algorithm=algorithm, horizon='21d', target='log1p_nominal_return',
            artifact_file=artifact, sha256=native[artifact]['sha256'],
            feature_count=len(native[artifact]['features']), status='EXPERIMENTAL_RANKING_UPGRADE',
            mape=100*result['mape'], mae_inr=result['mae'], directional_accuracy=100*result['accuracy'],
            rank_ic=result['ic'],
        ))
    release.update(
        manifest_version='0.15.0-research', training_cutoff=run['folds'][latest]['last_realization'],
        calibration_period='Per-fold purged inner validation',
        diagnostic_period=f"{min(run['folds'],key=int)} through {latest} annual OOS folds",
        ranking_artifact_manifest='artifact_manifest.json',
    )
    (directory/'manifest.json').write_text(json.dumps(json_safe(release),indent=2,allow_nan=False)+'\n')


def main(repo, output, years, model_output, annual_filings=None):
    if (output / 'ranking_walk_forward.json').exists():
        raise FileExistsError("Use a new output directory for the next research run")
    model_output.mkdir(parents=True, exist_ok=True)
    releases = model_output / 'releases'
    releases.mkdir(exist_ok=True)
    version = uuid4().hex
    with TemporaryDirectory(prefix='ranking-fit-',dir=releases) as path:
        staged = Path(path)
        result = run_experiment(repo, output, years, staged, annual_filings)
        read_completed_evaluation(output / 'ranking_walk_forward.json')
        update_model_manifest(staged,result,model_output/'legacy/manifest.json')
        path = staged / 'artifact_manifest.json'
        manifest = json.loads(path.read_text())
        manifest['artifacts']['manifest.json'] = {'sha256': sha256((staged / 'manifest.json').read_bytes()).hexdigest()}
        path.write_text(json.dumps(manifest, indent=2))
        staged.rename(releases / version)
        activate(model_output, version)


def run_experiment(repo, output, years, model_output, annual_filings=None):
    output.mkdir(parents=True, exist_ok=True)
    model_output.mkdir(parents=True, exist_ok=True)
    df, dates, clean, extra = prepare(repo, annual_filings)
    snapshot = df.loc[df.date.eq(dates[-1]), ['date','symbol','close','liquid',*clean,*extra]]
    snapshot.to_parquet(model_output/'features_latest.parquet',index=False)
    print(f'Panel prepared: {len(df)} observations, {len(clean)} core + {len(extra)} new predictors',flush=True)
    rebalances = set(dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    registry = {}
    validation_cache = {}
    train_dates = dates[::10]
    run = {'status': 'incomplete', 'features': clean,'extra':extra,'folds':{},'overall':{},'alerts':[],
           'coverage': {c: float(df[c].notna().mean()) for c in clean+extra},
           'dates': [str(dates[0].date()), str(dates[-1].date())]}
    latest = max(years)
    for fold in expanding_folds(df, dates, years):
        year=fold.year
        ful = set_targets(df.loc[fold.train])
        liq = set_targets(df.loc[fold.train & df.liquid.to_numpy()])
        test = df.loc[fold.test]
        liquid_test = test.loc[test.liquid]
        print(year, 'train',len(ful),'test',test[TARGET].notna().sum(),flush=True)
        session = run['folds'][year] = dict(train=len(ful),liquid_train=len(liq),models={},
                                          last_realization=str(ful[REALIZED].max().date()))
        def record(name, cohort, score, signal, price=None, trees=0, calibrated=None):
            signal = np.asarray(signal)
            obs = cohort.excess.to_numpy() if calibrated is not None else None
            result, daily, orders = score_predictions(cohort,score,signal,price,rebalances,obs)
            result.update(trees=trees)
            portfolio = simulate_portfolios(orders, scheduled=[d for d in rebalances if d.year == year])
            result.update(long=portfolio_metrics(portfolio,'long'),long_short=portfolio_metrics(portfolio,'spread'))
            if calibrated is not None:
                measured = cohort.excess.notna().to_numpy()
                truth = cohort.excess.to_numpy()[measured]>0
                prob = np.asarray(score)[measured]
                ref = np.full(len(prob),calibrated)
                result['bss'] = 1 - np.mean((prob-truth)**2)/np.mean((ref-truth)**2)
                result['reliability'] = reliability(pd.DataFrame(dict(prob=prob,truth=truth)))
            if result['accuracy'] > .60 or abs(result['ic']) > .15 or abs(result['nonoverlap_ic']) > .15:
                run['alerts'].append(dict(year=year, model=name, accuracy=result['accuracy'],
                                          ic=result['ic'], nonoverlap_ic=result['nonoverlap_ic'],base=result['base']))
            session['models'][name]=result
            summary = dict(result)
            if calibrated is not None:
                summary['model_squared_errors'] = float(np.square(prob-truth).sum())
                summary['ref_squared_errors'] = float(np.square(ref-truth).sum())
            summary['denominator'] = int(cohort[TARGET].notna().sum())
            registry.setdefault(name,[]).append((summary, daily, orders))
            print(' ',name,'trees',trees,'IC',round(result['ic'],4),flush=True)
        old = fit_lgb(thin(ful,train_dates,'log_ret'),F0,'log_ret',51,legacy=True)
        old_pred = old.predict(test[F0].fillna(0))
        for suffix, cohort, ref_train in [('',test,ful),(' [liquid]',liquid_test,liq)]:
            positions=test.index.get_indexer(cohort.index)
            for name, value in [('No-Change Random Walk',0),('Historical Mean',ref_train[TARGET].mean()),
                                ('Historical Median',ref_train[TARGET].median())]:
                p=np.full(len(cohort),value)
                record(name+suffix,cohort,p,p,p)
            model = HierarchicalShrinkageBaseline(alpha=.90).fit(ref_train)
            p,_=model.predict(cohort)
            record('Hierarchical Shrinkage'+suffix,cohort,p,p,p)
            p=np.expm1(old_pred[positions])
            record('Legacy F8 direct log refit'+suffix,cohort,p,p,p,old.num_trees())
        for name, features, target in [('T0',clean,'log_ret'),('T1 Rank',clean,'rank_target'),
                                       ('T2 Vol-Scaled Excess',clean,'vol_excess'),('T3 LTR',clean,'relevance'),
                                       ('T1 Rank + New Features',clean+extra,'rank_target')]:
            for suffix, train, cohort in [(' [full]',ful,test),(' [liquid]',liq,liquid_test)]:
                count=choose_count(train,dates,features,target,year,train_dates,validation_cache,suffix)
                fit=thin(train,train_dates,target)
                model=fit_lgb(fit,features,target,count)
                raw=model.predict(cohort[features])
                price=np.expm1(raw) if target=='log_ret' else None
                signals=price if price is not None else raw
                if target=='relevance':
                    signals=raw-np.median(model.predict(fit[features]))
                record(name+suffix,cohort,raw,signals,price,model.num_trees())
                if year==latest and target=='log_ret' and suffix==' [full]':
                    model.save_model(str(model_output/'lightgbm_21d.txt'))
        cat = fit_catboost(ful,dates,year,clean,train_dates,validation_cache)
        for suffix, cohort in [(' [full]',test),(' [liquid]',liquid_test)]:
            p=np.expm1(cat.predict(cohort[clean]))
            record('Regularized CatBoost T0'+suffix,cohort,p,p,p,cat.tree_count_)
        if year==latest:
            cat.save_model(str(model_output/'catboost_21d.cbm'))
        for suffix, train, cohort in [(' [full]',ful,test),(' [liquid]',liq,liquid_test)]:
            features=clean+extra
            count=choose_count(train,dates,features,'positive_excess',year,train_dates,validation_cache,suffix)
            model, calibrator, prior=fit_excess(train,dates,year,features,train_dates,count)
            raw=model.predict(cohort[features])
            prob=calibrator.predict(raw)
            sorted_scores=pd.DataFrame(dict(date=cohort.date,raw=raw,prob=prob,symbol=cohort.symbol)).sort_values(
                ['date','prob','raw','symbol'],kind='stable')
            bucket=sorted_scores.groupby('date').cumcount()
            size=sorted_scores.groupby('date').raw.transform('size')
            edge=(size*.20).astype(int)
            signal=pd.Series(np.select([bucket<edge,bucket>=size-edge],[-1,1],default=np.nan),
                             index=sorted_scores.index).reindex(cohort.index).to_numpy()
            record('Calibrated Top/Bottom 20%'+suffix,cohort,prob,signal,trees=model.num_trees(),calibrated=prior)
            if year==latest and suffix==' [liquid]':
                model.save_model(str(model_output/'excess_classifier_21d.txt'))
                (model_output/'excess_calibration_21d.json').write_text(json.dumps(dict(
                    x=calibrator.X_thresholds_.tolist(), y=calibrator.y_thresholds_.tolist(),
                    prior=prior, training_before=str(pd.Timestamp(year-1,7,1).date()), approved=False,
                ),indent=2))
        (output/'ranking_walk_forward.json').write_text(json.dumps(json_safe(run), indent=2, allow_nan=False))
    for name, items in registry.items():
        stats = [value for value, _, _ in items]
        total = sum(v['n'] for v in stats)
        def weighted(key):
            return sum(v[key]*v['n'] for v in stats)/total
        base, accuracy = weighted('base'), weighted('accuracy')
        daily=pd.concat([x[1] for x in items],ignore_index=True)
        non=daily.loc[daily.date.isin(rebalances),'ic']
        orders=[row for _,_,period in items for row in period]
        portfolio=simulate_portfolios(orders, scheduled=[d for d in rebalances if d.year in years])
        res=dict(n=total,coverage=total/sum(v['denominator'] for v in stats),accuracy=accuracy,
                 base=base,acc_vs_base=accuracy-max(base,1-base),ic=daily.ic.mean(),nonoverlap_ic=non.mean(),
                 daily_ir=daily.ic.mean()/daily.ic.std(),nonoverlap_ir=non.mean()/non.std(),spread=daily.spread.mean(),
                 long=portfolio_metrics(portfolio,'long'),long_short=portfolio_metrics(portfolio,'spread'))
        if 'mape' in stats[0]:
            res.update(mape=weighted('mape'),mae=weighted('mae'))
        if 'bss' in stats[0]:
            bins = pd.DataFrame([bucket for v in stats for bucket in v['reliability']])
            bins['mean_sum'] = bins['mean']*bins['n']
            bins['hit_sum'] = bins['hit']*bins['n']
            combined = bins.groupby('bin')[['n','mean_sum','hit_sum']].sum()
            combined['mean'] = combined.mean_sum/combined.n
            combined['hit'] = combined.hit_sum/combined.n
            res.update(bss=1-sum(v['model_squared_errors'] for v in stats)/sum(v['ref_squared_errors'] for v in stats),
                       reliability=combined.reset_index()[['bin','n','mean','hit']].to_dict('records'))
        run['overall'][name]=res
    verify_artifacts(model_output, clean, extra, latest)
    run['status'] = 'complete'
    (output/'ranking_walk_forward.json').write_text(json.dumps(json_safe(run), indent=2, allow_nan=False))
    return run


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('results/ranking_upgrade/new_run'))
    parser.add_argument('--models',type=Path,default=Path('models'))
    parser.add_argument('--annual-filings',type=Path)
    parser.add_argument('--years',nargs='+',type=int,default=list(range(2020,2027)))
    args=parser.parse_args()
    main(args.repo,args.output,sorted(set(args.years)),args.models,args.annual_filings)
