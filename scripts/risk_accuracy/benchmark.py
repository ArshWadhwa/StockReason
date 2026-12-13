"""Fit frozen risk challengers, score accepted snapshots, and settle later outcomes."""
import argparse
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import json
import sys
import time
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT=Path.cwd()
sys.path[:0]=[str(ROOT),str(ROOT/"scripts/quant_followup")]
from calibration_review import extended, flip_metrics, sha
from src.modules.common.cli import save
from src.modules.common.data_loader import PANEL, trailing
from src.modules.common.experiment import dates_for, masks, stride
from src.modules.common.market import future_vol, har_inputs, trailing_vol
from src.modules.common.metrics import classification
from src.modules.common.model import PARAMS
from src.modules.downside_conformal_var import evaluate as var
from src.modules.downside_conformal_var.baselines import normal_floor
from src.modules.liquidity_regime import features as liq_features, targets as liq_targets
from src.risk.intervals import compute_pinball_loss

H=21
MODULES=("liquidity","downside")
POINTER=ROOT/"data/refresh/accepted/current.json"


def design(panel, module):
    if module=="liquidity":
        future,current=liq_targets.targets(panel)
        x=liq_features.features(panel)
        impact=panel.matrix("amihud_illiquidity")
        spread=panel.matrix("hl_spread")
        levels={}
        for n in (5,21,63):
            levels[n]=panel.vector(liq_targets.composite(trailing(impact,n),trailing(spread,n)))
        x_extra=x.assign(impact_5=levels[5],impact_21=levels[21],impact_63=levels[63],
                         impact_5_vs_21=levels[5]-levels[21],impact_21_vs_63=levels[21]-levels[63])
        return x,x_extra,future,current,None
    y=var.targets(panel)
    vol60=trailing_vol(panel,60)
    x=var.features(panel)
    har=har_inputs(panel)
    return x,x,y,vol60,har


def matched(panel,module,y,current,har):
    if module=="liquidity":
        return masks(panel,H,y,current)
    return masks(panel,H,y,current,panel.vector(future_vol(panel,H)),*har.T)


def fit_models(panel,module,inputs,folder):
    x,extra,y,current,har=inputs
    split=matched(panel,module,y,current,har)
    train=split["train"]
    fit=stride(panel,train)
    if not fit.any():
        raise ValueError("No training rows")
    config={"module":module,"created_at":datetime.now(UTC).isoformat(),"training_panel_sha256":sha(PANEL),
            "training_rows":int(fit.sum()),"training_last":dates_for(panel,fit)["last"],
            "horizon":H,"parameters":PARAMS,"models":{}}
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/module
    if target.exists():
        raise FileExistsError("Frozen model bundle exists")
    with TemporaryDirectory(dir=folder) as tmp:
        work=Path(tmp)/"bundle"
        work.mkdir()
        if module=="liquidity":
            limit=float(np.median(y[train]))
            binary=(y>=limit).astype(int)
            regime=(current>=limit).astype(int)
            columns=["amihud_illiquidity","log_turnover"]
            imp=SimpleImputer().fit(x.loc[fit,columns])
            scaled=imp.transform(x.loc[fit,columns])
            norm=StandardScaler().fit(scaled)
            logistic=LogisticRegression().fit(norm.transform(scaled),binary[fit])
            persistence=[float((binary[fit & (regime==c)].sum()+1)/((fit & (regime==c)).sum()+2)) for c in (0,1)]
            config.update(limit=limit,persistence=persistence,logistic={
                "columns":columns,"missing":imp.statistics_.tolist(),"center":norm.mean_.tolist(),
                "scale":norm.scale_.tolist(),"weights":logistic.coef_[0].tolist(),
                "intercept":float(logistic.intercept_[0])})
            estimators=((name,lgb.LGBMClassifier(**PARAMS).fit(matrix.loc[fit],binary[fit]))
                        for name,matrix in (("control",x),("challenger",extra)))
        else:
            future=panel.vector(future_vol(panel,H))
            estimator=LinearRegression().fit(har[fit],future[fit]**2)
            config.update(har={"weights":estimator.coef_.tolist(),"intercept":float(estimator.intercept_)},
                          quartiles=np.quantile(current[train],[.25,.5,.75]).tolist())
            scale=np.maximum(current*np.sqrt(H),.005)
            estimators=((name,lgb.LGBMRegressor(**PARAMS,objective="quantile",alpha=.10).fit(
                x.loc[fit],target_values[fit])) for name,target_values in (("control",y),("challenger",y/scale)))
        for name,estimator in estimators:
            file=work/(name+".txt")
            estimator.booster_.save_model(str(file))
            config["models"][name]={"sha256":sha(file),"features":estimator.feature_name_}
        save(work/"manifest.json",config)
        work.rename(target)
    return split


def forecasts(module,folder,inputs,select):
    root=folder/module
    config=json.loads((root/"manifest.json").read_text())
    x,extra,_,current,har=inputs
    values={}
    for name,input_frame in (("control",x),("challenger",extra)):
        file=root/(name+".txt")
        meta=config["models"][name]
        if sha(file)!=meta["sha256"] or list(input_frame)!=meta["features"]:
            raise ValueError("Frozen model or feature order changed")
        values[name]=lgb.Booster(model_file=str(file)).predict(input_frame.loc[select],num_threads=4)
    if module=="liquidity":
        logistic=config["logistic"]
        raw=x.loc[select,logistic["columns"]].to_numpy()
        normalized=(np.where(np.isfinite(raw),raw,logistic["missing"])-logistic["center"])/logistic["scale"]
        values["logistic"]=expit(normalized@logistic["weights"]+logistic["intercept"])
        values["persistence"]=(current[select]>=config["limit"]).astype(int)
        values["calibrated_persistence"]=np.array(config["persistence"])[values["persistence"]]
    else:
        values["challenger"]*=np.maximum(current[select]*np.sqrt(H),.005)
        h=config["har"]
        vol=np.sqrt(np.maximum(har[select]@h["weights"]+h["intercept"],1e-8))
        values["har_normal"]=normal_floor(vol,H)
        values["vol60_normal"]=normal_floor(current[select],H)
    return config,values


def evaluate(module,y,current,values,config):
    if module=="downside":
        strata=np.searchsorted(config["quartiles"],current,side="right")
        results={}
        for name,score in values.items():
            width=np.maximum(-score,0)
            in_bounds=y>=score
            slices={}
            for k in range(4):
                selection=strata==k
                slices[f"Q{k+1}"]={"rows":int(selection.sum()),
                                    "coverage":float(in_bounds[selection].mean()) if selection.any() else None}
            results[name]={"coverage":float(in_bounds.mean()),"pinball":compute_pinball_loss(y,score,.10),
                           "mean_floor_width":float(width.mean()),"median_floor_width":float(np.median(width)),
                           "quartiles":slices}
        return results
    state=(current>=config["limit"])
    actual=(y>=config["limit"]).astype(int)
    return {key:classification(actual,score,state,values["calibrated_persistence"]) |
               flip_metrics(actual,state,score,.5) for key,score in values.items()}


def retrospective(module,panel,folder):
    inputs=design(panel,module)
    y,current=inputs[2:4]
    split=fit_models(panel,module,inputs,folder)
    result={}
    dates=panel.sessions[panel.day]
    partitions={"2023_calibration_reference":split["calibration"],
                "2024_to_oct23_exploratory":split["test"] & (dates<=pd.Timestamp("2026-10-23")),
                "oct26_to_nov11_previously_seen":split["test"] & (dates>=pd.Timestamp("2026-10-26"))}
    for name,select in partitions.items():
        config,values=forecasts(module,folder,inputs,select)
        result[name]={"sample":dates_for(panel,select),"metrics":evaluate(module,y[select],current[select],values,config)}
    return result


def capture(panel,source,root):
    ledger=root/"receipts"
    ledger.mkdir(parents=True,exist_ok=True)
    path=ledger/(source["as_of"]+".json")
    with (ledger/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            return path
        record={"as_of":source["as_of"],"source":source,"captured_at":datetime.now(UTC).isoformat(),
                "outcome_horizon":H,"status":"pending","modules":{}}
        for module in MODULES:
            inputs=design(panel,module)
            current,har=inputs[3:5]
            select=(panel.day==panel.day.max())&np.isfinite(current)
            if har is not None:
                select &= np.isfinite(har).all(axis=1)
            _,values=forecasts(module,root/"models",inputs,select)
            rows=[{"symbol":str(symbol),"current":float(current[select][i]),
                   **{key:float(column[i]) for key,column in values.items()}}
                  for i,symbol in enumerate(panel.raw.symbol.to_numpy()[select])]
            record["modules"][module]={"model_manifest_sha256":sha(root/"models"/module/"manifest.json"),
                                       "rows":rows}
        with TemporaryDirectory(dir=ledger) as tmp:
            p=Path(tmp)/"receipt.json"
            save(p,record)
            p.rename(path)
        return path


def settle(panel,root):
    days=panel.sessions
    calendar={str(d.date()):i for i,d in enumerate(days)}
    published=str(days[-1].date())
    status={"available_through":published,"receipts":[],"non_overlapping_matured_windows":0,
            "minimum_windows_for_review":6}
    completed=[]
    targets={}
    observed_by_date={}
    for path in sorted((root/"receipts").glob("20*.json")):
        receipt=json.loads(path.read_text())
        day=receipt["as_of"]
        i=calendar.get(day)
        if i is None:
            raise ValueError("Receipt session missing from verified calendar")
        mature=i+H<len(days)
        latest=str(days[i+H].date()) if mature else None
        summary={"as_of":day,"status":"pending","receipt_sha256":sha(path),"end_session":latest,
                 "scored_rows":{k:len(v["rows"]) for k,v in receipt["modules"].items()}}
        if mature:
            seen=datetime.fromisoformat(receipt["captured_at"]).astimezone(ZoneInfo("Asia/Kolkata")).date()
            if seen.isoformat()>=latest:
                summary["status"]="captured_too_late"
            else:
                summary.update(status="matured",metrics={})
                observed_by_date[i]={}
                for key in MODULES:
                    source=receipt["modules"][key]
                    path=root/"models"/key/"manifest.json"
                    if sha(path)!=source["model_manifest_sha256"]:
                        raise ValueError("Model manifest differs from frozen receipt")
                    config=json.loads(path.read_text())
                    if key not in targets:
                        targets[key]=liq_targets.targets(panel)[0] if key=="liquidity" else var.targets(panel)
                    actual=pd.DataFrame({"symbol":panel.raw.symbol,"outcome":targets[key]}).loc[panel.day==i]
                    rows=pd.DataFrame(source["rows"]).merge(actual,on="symbol",validate="one_to_one").dropna()
                    observed_by_date[i][key]=(rows,config)
                    values={k:rows[k].to_numpy() for k in rows if k not in {"symbol","current","outcome"}}
                    summary["metrics"][key]={"observed":len(rows),"missing":len(source["rows"])-len(rows),
                        "metrics":evaluate(key,rows.outcome.to_numpy(),rows.current.to_numpy(),values,config)
                                  if len(rows) else None}
                if all(m["observed"] for m in summary["metrics"].values()):
                    completed.append(i)
        status["receipts"].append(summary)
    last=-H
    selected=[]
    for i in completed:
        if i>=last+H:
            status["non_overlapping_matured_windows"]+=1
            last=i
            selected.append(i)
    status["assessment_status"]="insufficient_matured_windows"
    if len(selected)>=status["minimum_windows_for_review"]:
        status["assessment_status"]="initial_review"
        status["assessment"]=review_forward([observed_by_date[i] for i in selected])
    with TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)/"status.json"
        save(path,status)
        path.replace(root/"forward_status.json")


def review_forward(windows):
    output={}
    rng=np.random.default_rng(42)
    # Windows already have disjoint exchange sessions. Resample whole windows
    # and retain all paired stock results inside each window.
    draws=rng.integers(0,len(windows),(5000,len(windows)))
    for module in MODULES:
        runs=[window[module] for window in windows]
        config=runs[0][1]
        dates=[]
        for rows,_ in runs:
            names=[c for c in rows if c not in {"symbol","current","outcome"}]
            metrics=evaluate(module,rows.outcome.to_numpy(),rows.current.to_numpy(),
                             {key:rows[key].to_numpy() for key in names},config)
            dates.append({key:value["pinball" if module=="downside" else "brier"] for key,value in metrics.items()})
        losses=pd.DataFrame(dates)
        means=losses.mean()
        baseline=means.drop("challenger").idxmin()
        improvements=(losses[baseline]-losses["challenger"]).to_numpy()
        interval=np.quantile(improvements[draws].mean(axis=1),[.005,.995]).tolist()
        passed=bool(interval[0]>0 and means["challenger"]<means[baseline])
        coverage=None
        if module=="downside":
            rows=pd.concat([row for row,_ in runs],ignore_index=True)
            scores=evaluate(module,rows.outcome.to_numpy(),rows.current.to_numpy(),
                            {name:rows[name].to_numpy() for name in names},config)
            coverage=scores["challenger"]
            passed=(passed and .89<=coverage["coverage"]<=.91 and
                    all(v["coverage"] is not None and .85<=v["coverage"]<=.95 for v in coverage["quartiles"].values())
                    and coverage["mean_floor_width"]<=scores["har_normal"]["mean_floor_width"])
        output[module]=dict(passed=passed,mean_losses=means.to_dict(),paired_improvement_interval_99=interval,
                            strongest_baseline=baseline,downside_coverage=coverage)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","capture","watch"))
    p.add_argument("--module",choices=MODULES)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="fit":
        if args.module is None:
            p.error("--module is required for fit")
        panel,_=extended()
        save(args.output/f"{args.module}.json",retrospective(args.module,panel,args.output/"models"))
        return
    last_id=None
    while True:
        try:
            run=json.loads(POINTER.read_text())
            if run["run_id"]!=last_id:
                panel,source=extended()
                print(capture(panel,source,args.output),flush=True)
                settle(panel,args.output)
                last_id=run["run_id"]
        except (OSError,ValueError,KeyError) as exc:
            if args.mode!="watch":
                raise
            print(f"Risk receipt unavailable: {exc}",file=sys.stderr,flush=True)
        if args.mode!="watch":
            return
        time.sleep(60)


if __name__=="__main__":
    main()
