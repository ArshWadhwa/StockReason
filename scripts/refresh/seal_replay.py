"""Supplement a completed historical cutoff replay with literal delivery-date trims."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.refresh.prospective import make_delivery_cutoff
from scripts.refresh.refresh_scores import write
from scripts.refresh.sources import market_paths
from src.features.ownership import load_delivery_features_for_panel


def seal(stage,tape,first_proof,output):
    proof=json.loads(first_proof.read_text())
    if proof['status']!='verified':
        raise ValueError('Expected a successful causal replay.')
    features=pd.read_parquet(tape)
    stage_delivery=stage/market_paths(features.date.max().year)[2]
    columns=['delivery_pct','abnormal_delivery_ratio','delivery_pct_spread']
    source=ROOT/'data/indian-markets/delivery/nse'
    date_tests={}
    with TemporaryDirectory(dir=tape.parent,prefix='.verify-delivery-') as scratch:
        base=Path(scratch)
        common=base/'whole'
        common.mkdir()
        for year in source.glob('year=*'):
            (common/year.name).symlink_to(year.resolve())
        (base/'timing').mkdir()
        for day in proof['lookahead']:
            t=pd.Timestamp(day)
            delivery=make_delivery_cutoff(common,stage_delivery,t,base/'timing'/day)
            selected=features.loc[features.date.eq(t),['date','symbol']].copy()
            details=load_delivery_features_for_panel(selected,str(delivery)).set_index('symbol')
            expected=features.loc[features.date.eq(t)].set_index('symbol')
            pd.testing.assert_frame_equal(details.loc[expected.index,columns],expected[columns],check_exact=True)
            date_tests[day]={'delivery_sessions_after_t_removed':True,'rows':len(details)}
    proof['delivery_cutoff_checks']=date_tests
    with tape.open('rb') as stream:
        proof['feature_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    write(output,proof)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('stage','tape','initial_proof','output'):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    seal(args.stage,args.tape,args.initial_proof,args.output)
