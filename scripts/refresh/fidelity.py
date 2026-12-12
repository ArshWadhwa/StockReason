"""Reproduce and seal the frozen 2026 T1 fits after the offline feature gate."""
import argparse
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.dataset_value.experiment import measurement
from scripts.refresh.refresh_scores import TAPE, write
from src.evaluation.ranking_experiment import PARAMS, choose_count, fit_lgb, prepare, thin
from src.evaluation.walk_forward import REALIZED, TARGET, expanding_folds

MODEL='models/experimental/t1_2026fold'


def digest(path):
    with path.open('rb') as blob:
        return hashlib.file_digest(blob,'sha256').hexdigest()


def score_fidelity(ref, new, field):
    merged=ref.merge(new,on=['date','symbol'],how='outer',validate='one_to_one',indicator=True)
    require=merged['_merge'].eq('both').all() and len(merged)>0
    present=merged[field].notna()&merged.new_score.notna()
    same=merged.loc[present].sort_values(['date','symbol']).reset_index(drop=True)
    rank=same.groupby('date')[[field,'new_score']].rank(ascending=False,method='first')
    order=float(rank[field].eq(rank.new_score).mean()) if len(rank) else 0.
    a=measurement(same,field,set()).ic.mean()
    b=measurement(same,'new_score',set()).ic.mean()
    diff=(same[field]-same.new_score).abs()
    return {'rows':len(merged),'matched_rows':len(same),'key_sets_match':bool(require),
            'identical_rank_fraction':order,'max_absolute_score_difference':float(diff.max()) if len(diff) else None,
            'baseline_2026_rank_ic':float(a),'reproduced_2026_rank_ic':float(b),
            'passed':bool(require and present.all() and order>=.999 and np.isfinite(a) and np.isfinite(b) and abs(a-b)<=.001)}


def fit_frozen(root, parity_report, destination, evidence):
    gate=json.loads(parity_report.read_text())
    if gate['failed_against_prepared'] or gate['failed_against_snapshot'] or gate['liquid_disagreements']:
        raise ValueError('The raw feature parity checks did not pass.')
    if len(gate['prepared'])!=58 or gate['sessions']!=60 or gate['relative_tolerance']!=1e-6:
        raise ValueError('Missing complete parity evidence.')
    if destination.exists():
        raise FileExistsError('Refusing to overwrite the frozen model directory.')
    baseline=json.loads((root/'results/dataset_experiments/baseline.json').read_text())
    reference=pd.read_parquet(root/TAPE,filters=[('date','>=',pd.Timestamp(2026,1,1))])
    frame,dates,base,extras=prepare(root)
    features=base+extras
    if len(features)!=58:
        raise ValueError('The preserved T1 input list was not reproduced.')
    grid=dates[::10]
    fold=next(expanding_folds(frame,dates,[2026]))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent,prefix='.t1-attempt-') as scratch:
        work=Path(scratch)/'bundle'
        work.mkdir()
        checks={}
        bundle={'model':'T1 Rank + New Features','fold_year':2026,'feature_order':features,
                'calendar_training_cutoff':'2025-12-31','parameters':PARAMS,'tree_candidates':[24,48,80],
                'label':'within-date, within-cohort percentile rank of 21-session nominal return minus 0.5',
                'training_stride_sessions':10,'sessions_embargo':21,'built_at':datetime.now(UTC).isoformat(),
                'records':{},'sources':{str(p):digest(root/p) for p in (TAPE,'docs/refresh/protected.sha256')},
                'feature_parity_sha256':digest(parity_report)}
        counts={}
        for cohort in ('full','liquid'):
            field=f'score_{cohort}'
            eligible=frame.liquid.to_numpy() if cohort=='liquid' else np.ones(len(frame),dtype=bool)
            train=frame.loc[fold.train&eligible,['date',TARGET,REALIZED,*features]].copy()
            train['rank_target']=train.groupby('date')[TARGET].rank(pct=True)-.5
            tree_count=choose_count(train,dates,features,'rank_target',2026,grid,counts,cohort)
            if tree_count!=baseline[cohort]['2026']['trees']:
                raise ValueError(f'{cohort} original tree selection did not reproduce.')
            fit=thin(train,grid,'rank_target')
            model=fit_lgb(fit,features,'rank_target',tree_count)
            scorable=frame.loc[fold.test&eligible,['date','symbol',*features]]
            scored=scorable[['date','symbol']].assign(new_score=model.predict(scorable[features],num_threads=4))
            ref=reference.loc[reference[field].notna(),['date','symbol',TARGET,field]]
            check=score_fidelity(ref,scored,field)
            checks[cohort]=check
            print(cohort,check,flush=True)
            if check['passed']:
                path=work/f'{cohort}.txt'
                model.save_model(str(path))
                bundle['records'][cohort]={'path':path.name,'sha256':digest(path),'trees':tree_count,
                                           'fit_rows':len(fit),'last_fit_date':str(fit.date.max().date()),
                                           'last_fit_realization':str(fit[REALIZED].max().date())}
            del train, fit, model, scored, scorable
        success=all(r['passed'] for r in checks.values())
        report={'status':'verified' if success else 'fidelity_blocked','checks':checks}
        write(evidence,report)
        if success:
            bundle['fidelity_sha256']=digest(evidence)
            write(work/'manifest.json',bundle)
            work.rename(destination)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    args=parser.parse_args()
    outcome=fit_frozen(ROOT,args.parity,ROOT/MODEL,args.evidence)
    raise SystemExit(outcome['status']!='verified')
