"""Chronological follow-up runs on dated saved inputs."""
import argparse
from datetime import UTC, datetime
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from src.modules.common.cli import save
from src.modules.common.data_loader import FILE, Panel, load
from src.modules.common.experiment import dates_for, masks, stride
from src.modules.common.har_rv import fit_har
from src.modules.common.market import future_vol, har_inputs, trailing_vol
from src.modules.common.metrics import classification, finite_quantile
from src.modules.common.model import classifier
from src.modules.delivery_churn.baselines import probabilities
from src.modules.downside_conformal_var.baselines import normal_floor
from src.modules.downside_conformal_var import evaluate as var
from src.modules.liquidity_regime import targets as liq_targets, features as liq_features

LAST_HISTORICAL = pd.Timestamp("2026-10-23")
CANONICAL_LAST = pd.Timestamp("2026-11-23")
H = 21


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def extended():
    original = load()
    pointer_file = ROOT/"data/refresh/accepted/current.json"
    pointer = json.loads(pointer_file.read_text())
    snapshot = ROOT/pointer["bundle"]/"manifest.json"
    manifest = json.loads(snapshot.read_text())
    feature_path = ROOT/pointer["features"]
    price_path = ROOT/pointer["adjusted_prices"]
    for path in (feature_path,price_path):
        key = str(path.relative_to(ROOT))
        if sha(path) != manifest["sources"][key]["sha256"]:
            raise ValueError("Verified refresh inputs changed")
    feature_hash = manifest["sources"][pointer["features"]]["sha256"]
    proof = None
    for key in pointer["supporting_sources"]:
        if not key.endswith(".json"):
            continue
        candidate = ROOT / key
        if sha(candidate) != manifest["sources"][key]["sha256"]:
            raise ValueError("Accepted verification evidence changed")
        evidence = json.loads(candidate.read_text())
        if evidence.get("status") == "verified" and evidence.get("feature_sha256") == feature_hash:
            proof = key
            break
    if proof is None:
        raise ValueError("The accepted feature archive has no matching causal verification")
    append = pd.read_parquet(feature_path, columns=["date","symbol",*sorted(FILE-{"turnover"})])
    append = append.loc[append.date.gt(original.sessions.max())]
    price = pd.read_parquet(price_path, columns=["date","symbol","series","turnover"])
    price["date"] = pd.to_datetime(price.date)
    prior_count = len(append)
    append = append.merge(price.loc[price.series.eq("EQ"), ["date","symbol","turnover"]],
                          on=["date","symbol"],validate="one_to_one")
    if not prior_count or len(append) != prior_count or append.date.max() != pd.Timestamp(pointer["as_of"]):
        raise ValueError("Accepted extension is missing a complete scored date")
    # Ensure archived cross-boundary tapes and supplied manifests agree on dates.
    if sorted(append.date.dt.strftime("%Y-%m-%d").unique()) != pointer["calendar_sessions"]:
        raise ValueError("Accepted exchange sessions differ from feature tape")
    combined = pd.concat([original.raw,append],ignore_index=True)
    return Panel(combined), dict(as_of=pointer["as_of"], feature_file=pointer["features"],
                                  feature_sha256=feature_hash, causal_verification=proof, price_file=pointer["adjusted_prices"],
                                  snapshot=str(snapshot.relative_to(ROOT)), snapshot_sha256=sha(snapshot))


def select_threshold(y, current, prob, floor=.7559):
    minimum = max(floor, f1_score(y,current,average="macro",zero_division=0))
    options=[]
    for threshold in np.arange(5,96)/100:
        predicted = prob>=threshold
        macro = f1_score(y,predicted,average="macro",zero_division=0)
        flip_f1 = f1_score(y!=current,predicted!=current,zero_division=0)
        if macro >= minimum:
            options.append((float(flip_f1),-abs(.5-threshold),float(threshold),float(macro)))
    selected = max(options,default=None)
    return (selected[2] if selected else .5), dict(persistence_macro_floor=float(minimum),
            feasible_count=len(options), selected_calibration_macro_f1=selected[3] if selected else None,
            selected_calibration_flip_f1=selected[0] if selected else None)


def flip_metrics(y, state, probability, threshold):
    p = probability >= threshold
    onset=(state==0)&(y==1)
    recovery=(state==1)&(y==0)
    return dict(rows=len(y),macro_f1=float(f1_score(y,p,average="macro",zero_division=0)),
                flip_f1=float(f1_score(y!=state,p!=state,zero_division=0)),
                onset_recall=float(p[onset].mean()) if onset.any() else None,
                recovery_recall=float((~p[recovery]).mean()) if recovery.any() else None,
                alerts=int((p!=state).sum()))


def write_scores(path, name, panel, today, lineage, values):
    """Exclusive local receipt. The real write time is stored with the scoring date."""
    if not today.any():
        raise ValueError("No scoreable rows in the snapshot")
    stamp = datetime.now(UTC)
    parent = path / "ledger"
    parent.mkdir(parents=True, exist_ok=True)
    filename=parent / f"{name}-{stamp.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    rows = [{"symbol":str(symbol), **{field:float(column[i]) for field,column in values.items()}}
            for i,symbol in enumerate(panel.raw.symbol.to_numpy()[today])]
    receipt={"module":name, "captured_at":stamp.isoformat(),"source":lineage,
             "outcome_horizon":H,"row_count":len(rows),"rows":rows}
    with filename.open("x") as stream:
        json.dump(receipt,stream,allow_nan=False)
        stream.write("\n")
    return {"path":str(filename.relative_to(path)), "sha256":sha(filename),"rows":len(rows),
            "captured_at":stamp.isoformat()}


def liquidity(path):
    panel, provenance = extended()
    y, current = liq_targets.targets(panel)
    split = masks(panel,H,y,current)
    sessions = panel.sessions[panel.day]
    train,cal,test = (split[k] for k in ("train","calibration","test"))
    historical = test & (sessions<=LAST_HISTORICAL)
    extension = test & (sessions>LAST_HISTORICAL)
    latest = (sessions==panel.sessions.max()) & np.isfinite(current)
    limit = np.median(y[train])
    label, state = (y>=limit).astype(int),(current>=limit).astype(int)
    active = cal | test | latest
    pred = np.full(len(y),np.nan)
    pred[active]=classifier(liq_features.features(panel),label,stride(panel,train),active)
    threshold,selection=select_threshold(label[cal],state[cal],pred[cal])
    result=dict(selection=selection, threshold=threshold, threshold_source="purged 2023 only",
                training_target_cutoff=float(limit), evidence={})
    for name, group in (("calibration",cal),("historical_exploratory",historical),
                        ("post_october_saved_outcomes",extension)):
        result["evidence"][name] = dict(span=dates_for(panel,group),
            default=flip_metrics(label[group],state[group],pred[group],.5),
            calibrated=flip_metrics(label[group],state[group],pred[group],threshold),
            persistence=flip_metrics(label[group],state[group],state[group],.5))
    result["ledger"]=write_scores(path,"liquidity",panel,latest,provenance,
                                  {"high_impact_probability":pred[latest],
                                   "high_impact_threshold":np.full(latest.sum(),threshold)})
    return result


def rolling_adjustments(day, residual, calibration, test_original, scoring, window=126):
    """Update only after a whole 21-session outcome is observable."""
    allowed = (calibration | test_original) & np.isfinite(residual)
    positions=np.unique(day[allowed])
    order=np.argsort(day[allowed],kind="stable")
    ordered_days=day[allowed][order]
    ordered_values=residual[allowed][order]
    result={}
    for today in scoring:
        stop=positions.searchsorted(today-H,side="left")
        if stop < window:
            continue
        selected=positions[stop-window:stop]
        lo,hi=np.searchsorted(ordered_days,[selected[0],selected[-1]+1])
        q,k=finite_quantile(ordered_values[lo:hi],.10)
        assert selected[-1]+H < today
        result[int(today)]=(q,int(selected[0]),int(selected[-1]),int(hi-lo),k)
    return result


def downside(path):
    panel,provenance=extended()
    y,vol60=var.targets(panel),trailing_vol(panel,60)
    har_x=har_inputs(panel)
    future=panel.vector(future_vol(panel,H))
    split=masks(panel,H,y,vol60,future,*har_x.T)
    train,cal,test=[split[k] for k in ("train","calibration","test")]
    sessions=panel.sessions[panel.day]
    historical=test & (sessions<=LAST_HISTORICAL)
    extension=test & (sessions>LAST_HISTORICAL)
    latest=(sessions==panel.sessions.max()) & np.isfinite(vol60) & np.isfinite(har_x).all(axis=1)
    fit=stride(panel,train)
    pred=var.predict(var.features(panel),y,fit,cal|test|latest)
    scale=np.maximum(vol60*np.sqrt(H),.005)
    raw_residual=(pred-y)
    additive,k1=finite_quantile(raw_residual[cal],.10)
    scaled,k2=finite_quantile((raw_residual/scale)[cal],.10)
    adjustments=rolling_adjustments(panel.day,raw_residual/scale,cal,test,np.unique(panel.day[test|latest]))
    values=np.full(len(panel.sessions),np.nan)
    for day, record in adjustments.items():
        values[day]=record[0]
    har=fit_har(har_x,future,fit)
    forecasts={"raw":pred,"static_additive":pred-additive,"static_scaled":pred-scaled*scale,
               "rolling_scaled":pred-values[panel.day]*scale,
               "har_normal":normal_floor(har,H),"vol60_normal":normal_floor(vol60,H)}
    quartiles=np.quantile(vol60[train],[.25,.5,.75])
    results={}
    for name,m in (("historical_exploratory",historical),("post_october_saved_outcomes",extension)):
        report={key:var.coverage(y[m],q[m],vol60[m],quartiles) for key,q in forecasts.items()
                if np.isfinite(q[m]).all()}
        results[name]=dict(span=dates_for(panel,m), metrics=report)
    day=int(panel.day[latest][0])
    stamp=adjustments.get(day)
    if stamp is None:
        raise ValueError("Prospective rolling floor lacks mature calibration")
    q1,q2=[str(panel.sessions[k].date()) for k in stamp[1:3]]
    result=dict(static_additive=additive,static_scaled=scaled,static_order=[k1,k2],
                rolling_days=126,last_calibration=dict(first=q1,last=q2,rows=stamp[3],order=stamp[4]),
                evidence=results)
    result["ledger"]=write_scores(path,"downside",panel,latest,provenance,
                                {key:forecasts[key][latest] for key in ("raw","static_additive","static_scaled","rolling_scaled")})
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("module",choices=("liquidity","downside"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    save(args.output/f"{args.module}.json",globals()[args.module](args.output))
