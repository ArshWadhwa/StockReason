"""Build local, timestamped output from the sealed delivery and risk estimators."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration_review import ROOT, extended, sha, stride, masks, write_scores, save
from src.modules.delivery_churn import features as delivery_features, targets as delivery_targets
from src.modules.delivery_churn.model import predict as delivery_predict
from src.modules.pairwise_risk_ranking import features as risk_features, targets as risk_targets
from src.modules.pairwise_risk_ranking.model import predict as risk_predict
from src.modules.common.market import har_inputs, trailing_vol


def lock_check():
    lock = ROOT/"docs/quant_modules/prototype_lock.json"
    expected = json.loads(lock.read_text())
    if not expected or any(sha(ROOT/p)!=digest for p,digest in expected.items()):
        raise ValueError("Original model configuration or benchmark no longer matches its lock")
    return {"lock_file":str(lock.relative_to(ROOT)), "lock_sha256":sha(lock)}


def prototype(name,path):
    provenance = lock_check()
    panel,evidence = extended()
    provenance.update(evidence)
    today = panel.day == panel.day.max()
    if name == "delivery":
        y,state = delivery_targets.targets(panel)
        train = masks(panel,delivery_targets.H,y,state)["train"]
        cutoff = float(np.median(y[train]))
        current = today & np.isfinite(state)
        probability = delivery_predict(delivery_features.features(panel),(y>=cutoff).astype(int),
                                       stride(panel,train),current)
        fields={"settlement_delivery_heavy_probability":probability,
                "forward_delivery_share_cutoff_pct":np.full(current.sum(),cutoff)}
        description="Forecast of whether delivery share will exceed the training-period cutoff. The settlement data does not identify investor type."
    else:
        risk,ret,adverse=risk_targets.targets(panel)
        har=har_inputs(panel)
        v60,v20=trailing_vol(panel,60),trailing_vol(panel,20)
        train=masks(panel,risk_targets.H,risk,ret,adverse,v60,v20,*har.T)["train"]
        current=today & np.isfinite(v60)
        forecast=risk_predict(risk_features.features(panel),risk,stride(panel,train),current,
                              positive=True)[current]
        order=np.lexsort((panel.raw.symbol.to_numpy()[current],-forecast))
        rank=np.empty(len(order),int)
        rank[order]=np.arange(1,len(order)+1)
        fields={"forecast_daily_rms_return":forecast,"volatility_rank_high_to_low":rank}
        description="Relative ordering by forecast daily volatility over the next 21 trading sessions."
    ledger=write_scores(path,f"prototype-{name}",panel,current,provenance,fields)
    return dict(status="local research prototype",description=description,as_of=provenance["as_of"],
                train_fit_rows=int(stride(panel,train).sum()), fields=list(fields), source=provenance, ledger=ledger)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("module",choices=("delivery","risk"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    save(args.output/f"prototype_{args.module}.json",prototype(args.module,args.output))
