"""Fit the 2027 T1 pair from the frozen research panel and replay unseen December inputs."""
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.refresh.fidelity import MODEL, ROOT, digest, write
from src.evaluation.ranking_experiment import PARAMS, choose_count, fit_lgb, prepare, thin
from src.evaluation.walk_forward import REALIZED, TARGET, purged_training

NEXT = 'models/experimental/t1_2027fold'


def fit(root):
    destination = root / NEXT
    if destination.exists():
        raise FileExistsError('Existing fold preserved. Verify the saved bundle.')
    prior = json.loads((root / MODEL / 'manifest.json').read_text())
    current = json.loads((root / 'data/refresh/accepted/current.json').read_text())
    replay = pd.read_parquet(root / current['features'])
    frame, dates, base, extra = prepare(root)
    features = base + extra
    if features != prior['feature_order'] or PARAMS != prior['parameters']:
        raise ValueError('T1 settings changed')
    cutoff = pd.Timestamp('2027-01-01')
    mask = purged_training(frame, cutoff, dates) & frame.date.lt('2026-10-26')
    if replay.empty or replay.date.min() <= dates.max() or replay.date.max() >= cutoff:
        raise ValueError('Expected independent late 2026 feature rows')
    bundle = {k: prior[k] for k in ('model', 'feature_order', 'parameters', 'label',
                                   'training_stride_sessions', 'sessions_embargo', 'tree_candidates')}
    bundle.update(fold_year=2027, calendar_training_cutoff=str(dates.max().date()),
                  embargo_starts=str(dates[-21].date()), records={}, built_at=datetime.now(UTC).isoformat(),
                  replay_source=current['features'], replay_sha256=digest(root / current['features']),
                  replay_dates=sorted(replay.date.dt.strftime('%Y-%m-%d').unique()))
    with TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp) / 'bundle'
        work.mkdir()
        for cohort in ('full', 'liquid'):
            liquid = cohort == 'liquid'
            train = frame.loc[mask & frame.liquid if liquid else mask,
                              ['date', TARGET, REALIZED, *features]].copy()
            train['rank_target'] = train.groupby('date')[TARGET].rank(pct=True) - .5
            trees = choose_count(train, dates, features, 'rank_target', 2027, dates[::10], {}, cohort)
            sample = thin(train, dates[::10], 'rank_target')
            if sample[REALIZED].max() >= replay.date.min() or sample.date.max() >= dates[-21]:
                raise ValueError('Replay overlaps training')
            held = replay.loc[replay.liquid] if liquid else replay
            model = fit_lgb(sample, features, 'rank_target', trees)
            path = work / (cohort + '.txt')
            model.save_model(str(path))
            saved = lgb.Booster(model_file=str(path))
            predicted = saved.predict(held[features], num_threads=4)
            repeat = fit_lgb(sample, features, 'rank_target', trees)
            if (not len(held) or not np.isfinite(predicted).all() or not np.array_equal(
                    predicted, repeat.predict(held[features], num_threads=4))):
                raise ValueError('Independent replay mismatch')
            bundle['records'][cohort] = dict(path=path.name, sha256=digest(path), trees=trees,
                fit_rows=len(sample), last_fit_date=str(sample.date.max().date()),
                last_fit_realization=str(sample[REALIZED].max().date()), replay_rows=len(held),
                replay_max_difference=0.0)
        write(work / 'manifest.json', bundle)
        work.rename(destination)
    print(json.dumps(bundle['records'], indent=2))


if __name__ == '__main__':
    fit(ROOT)
