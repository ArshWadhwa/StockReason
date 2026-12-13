"""Freeze and capture the raw downside model when a new saved session appears."""
import argparse
from contextlib import contextmanager
from datetime import UTC, datetime
import fcntl
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT/"scripts/quant_followup")]
from calibration_review import H, extended, sha
from src.modules.common.data_loader import PANEL, load
from src.modules.common.experiment import masks, stride
from src.modules.common.market import future_vol, har_inputs, trailing_vol
from src.modules.common.model import PARAMS
from src.modules.downside_conformal_var import evaluate as var

POINTER = ROOT/"data/refresh/accepted/current.json"


@contextmanager
def ledger_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".ledger.lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def freeze(folder):
    target=folder/"raw_downside_model"
    with ledger_lock(folder):
        if target.exists():
            return
        panel=load()
        y=var.targets(panel)
        future=panel.vector(future_vol(panel,H))
        vol60=trailing_vol(panel,60)
        har_x=har_inputs(panel)
        train=stride(panel,masks(panel,H,y,vol60,future,*har_x.T)["train"])
        columns=var.features(panel)
        estimator=lgb.LGBMRegressor(**PARAMS,objective="quantile",alpha=.10)
        estimator.fit(columns.loc[train],y[train])
        with TemporaryDirectory(dir=folder) as tmp:
            candidate=Path(tmp)/"model"
            candidate.mkdir()
            model_path=candidate/"model.txt"
            estimator.booster_.save_model(str(model_path))
            record={"algorithm":"LightGBM quantile regression","quantile":.10,"target_horizon_sessions":H,
                    "constructed_at":datetime.now(UTC).isoformat(),"training_rows":int(train.sum()),
                    "training_last":str(panel.sessions[panel.day[train]].max().date()),
                    "training_panel_sha256":sha(PANEL),"feature_order":list(columns),
                    "sha256":sha(model_path),"parameters":PARAMS}
            (candidate/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")
            candidate.rename(target)


def capture(folder):
    model_dir=folder/"raw_downside_model"
    ledger=folder/"raw_ledger"
    ledger.mkdir(parents=True,exist_ok=True)
    with ledger_lock(ledger):
        current=json.loads(POINTER.read_text())["as_of"]
        if (ledger/f"{current}.json").is_file():
            return None
        model_path=model_dir/"model.txt"
        manifest_path=model_dir/"manifest.json"
        manifest=json.loads(manifest_path.read_text())
        if sha(model_path)!=manifest["sha256"]:
            raise ValueError("Frozen downside model checksum changed")
        panel,source=extended()
        date=source["as_of"]
        dest=ledger/f"{date}.json"
        if dest.is_file():
            return None
        if list(ledger.glob("20*.json")) and date<max(p.stem for p in ledger.glob("20*.json")):
            raise ValueError("Published snapshot date regressed")
        volatility=trailing_vol(panel,60)
        mask=(panel.day==panel.day.max()) & np.isfinite(volatility) & np.isfinite(har_inputs(panel)).all(axis=1)
        features=var.features(panel)
        if list(features)!=manifest["feature_order"] or not mask.any():
            raise ValueError("No valid feature matrix for current snapshot")
        booster=lgb.Booster(model_file=str(model_path))
        pred=booster.predict(features.loc[mask],num_threads=4)
        stamp=datetime.now(UTC)
        rows=[{"symbol":str(symbol),"return_floor":float(val)}
              for symbol,val in zip(panel.raw.symbol[mask],pred,strict=True)]
        data=dict(as_of=date,captured_at=stamp.isoformat(),horizon_sessions=H,quantile=.10,
                  status="forward_validation",model_sha256=manifest["sha256"],
                  model_manifest_sha256=sha(manifest_path),source=source,rows=rows)
        with TemporaryDirectory(dir=ledger) as tmp:
            temporary=Path(tmp)/"receipt.json"
            temporary.write_text(json.dumps(data,allow_nan=False)+"\n")
            temporary.rename(dest)
        return dest


def reconcile(folder):
    ledger=folder/"raw_ledger"
    summary=folder/"maturity"
    summary.mkdir(parents=True,exist_ok=True)
    with ledger_lock(summary):
        pointer=json.loads(POINTER.read_text())
        output=summary/f"{pointer['run_id']}.json"
        if output.is_file():
            return None
        sessions=sorted(set(pointer["calendar_sessions"]))
        dates={day:i for i,day in enumerate(sessions)}
        records=[]
        for path in sorted(ledger.glob("20*.json")):
            receipt=json.loads(path.read_text())
            position=dates.get(receipt["as_of"])
            mature=position is not None and position+H<len(sessions)
            records.append((path,receipt,sessions[position+H] if mature else None))
        rows=[]
        if any(end for _,_,end in records):
            tape=ROOT/pointer["tape"]
            bundle=ROOT/pointer["bundle"]/"manifest.json"
            if sha(tape)!=json.loads(bundle.read_text())["sources"][pointer["tape"]]["sha256"]:
                raise ValueError("Saved outcome tape checksum changed")
            dates_with_receipts=[pd.Timestamp(r["as_of"]) for _,r,end in records if end]
            returns=pd.read_parquet(tape,columns=["date","symbol","target_return_nominal_21d",
                                                   "target_realization_date_21d"],
                                    filters=[("date","in",dates_with_receipts)])
        for path,receipt,end in records:
            item={"as_of":receipt["as_of"],"receipt_sha256":sha(path),"total_rows":len(receipt["rows"]),
                  "outcome_session":end,"status":"pending"}
            if end:
                if datetime.fromisoformat(receipt["captured_at"]).astimezone(ZoneInfo("Asia/Kolkata")).date().isoformat()>=end:
                    item["status"]="captured_too_late"
                else:
                    result=returns.loc[returns.date.eq(pd.Timestamp(receipt["as_of"]))
                                       & returns.target_realization_date_21d.eq(pd.Timestamp(end))]
                    matched=pd.DataFrame(receipt["rows"]).merge(result,on="symbol",validate="one_to_one")
                    observed=matched.dropna(subset=["target_return_nominal_21d"])
                    item.update(status="matured",outcomes=len(observed),missing=item["total_rows"]-len(observed),
                                coverage=(float(observed.target_return_nominal_21d.ge(observed.return_floor).mean())
                                          if len(observed) else None))
            rows.append(item)
        with TemporaryDirectory(dir=summary) as tmp:
            working=Path(tmp)/"status.json"
            working.write_text(json.dumps({"through":pointer["as_of"],"receipts":rows},indent=2)+"\n")
            working.rename(output)
        return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--watch",action="store_true",help="Poll the saved snapshot every minute.")
    args=parser.parse_args()
    freeze(args.output)
    while True:
        try:
            path=capture(args.output)
            if path:
                print(path,flush=True)
            status=reconcile(args.output)
            if status:
                print(status,flush=True)
        except (OSError,ValueError,KeyError) as exc:
            if not args.watch:
                raise
            print(f"Capture blocked: {exc}",file=sys.stderr,flush=True)
        if not args.watch:
            return
        time.sleep(60)


if __name__=="__main__":
    main()
