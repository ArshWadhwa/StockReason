"""Run the frozen filing benchmark from the StockReason project root."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.modules.common.cli import save
from src.modules.common.data_loader import PANEL, Panel, forward, trailing
from src.modules.common.metrics import classification
from src.modules.delivery_churn.baselines import probabilities

SOURCE = ROOT/"data/external/corporate_announcements/nse_corporate_announcements_2024_onward.parquet"


def timing(broadcast, dissemination, sessions):
    earliest = broadcast.dt.normalize()
    latest = (dissemination + pd.Timedelta(hours=5, minutes=30)).dt.normalize()
    return earliest, latest, sessions.searchsorted(earliest,side="left")-1, sessions.searchsorted(latest,side="right")


def bursts(symbol, stamp):
    output = np.zeros(len(stamp),dtype=np.int32)
    t = stamp.to_numpy(dtype="datetime64[ns]")
    for indices in symbol.groupby(symbol,sort=False).indices.values():
        order = indices[np.argsort(t[indices],kind="stable")]
        values = t[order]
        output[order] = np.searchsorted(values,values,"left") - np.searchsorted(
            values,values-np.timedelta64(7,"D"),"left")
    return output


def arrays():
    fields=["date","symbol","volume","turnover","ret_1d"]
    panel=Panel(pd.read_parquet(PANEL,columns=fields,filters=[("date",">=",pd.Timestamp("2023-09-01"))]))
    events=pd.read_parquet(SOURCE,columns=["seq_id","symbol","isin","category","summary","broadcast_ts","dissemination_ts"])
    start_rows=len(events)
    events=events.loc[events.broadcast_ts.notna()&events.dissemination_ts.notna()
                      &events.dissemination_ts.ge(events.broadcast_ts)
                      &events.category.ne("Spurt in Volume")].copy().reset_index(drop=True)
    events["prior_filing_count"]=bursts(events.symbol,events.dissemination_ts)
    earlier,later,last,first=timing(events.broadcast_ts,events.dissemination_ts,panel.sessions)
    events=events.assign(earliest=earlier,latest=later,last=last,first=first,
                         stock=panel.symbols.get_indexer(events.symbol))
    events=events.sort_values(["dissemination_ts","seq_id"],kind="stable")
    valid=events.stock.ge(0)&events["last"].ge(22)&events["first"].add(2).lt(len(panel.sessions))
    eligible=events.loc[valid].drop_duplicates(["symbol","first"]).copy()
    vendor=ROOT/"data/indian-markets"
    identity_code=pd.Index(pd.unique(eligible["isin"].dropna()))
    identities=np.full(panel.shape,-1,dtype=np.int32)
    for year in (2023,2024,2025,2026):
        data=pd.read_parquet(vendor/f"nse/year={year}/nse_{year}.parquet",
                             columns=["date","symbol","isin"],filters=[("series","==","EQ")])
        d=panel.sessions.get_indexer(pd.to_datetime(data.date))
        s=panel.symbols.get_indexer(data.symbol)
        mask=(d>=0)&(s>=0)
        if data.loc[mask,["date","symbol"]].duplicated().any():
            raise ValueError("Duplicate EQ keys in the identity source")
        identities[d[mask],s[mask]]=identity_code.get_indexer(data["isin"][mask])
    actions=np.zeros(panel.shape,bool)
    for year in (2024,2025,2026):
        marks=pd.read_parquet(vendor/f"actions/nse_{year}.parquet",columns=["ex_date","symbol"])
        d=panel.sessions.get_indexer(pd.to_datetime(marks.ex_date))
        s=panel.symbols.get_indexer(marks.symbol)
        m=(d>=0)&(s>=0)
        actions[d[m],s[m]]=True
    f,l,s=(eligible[k].to_numpy() for k in ("first","last","stock"))
    isin=identity_code.get_indexer(eligible["isin"])
    correct=(isin>=0)
    for d in (l,l-19,f,f+1,f+2):
        correct &= identities[d,s] == isin
    structural=np.logical_or.reduce([actions[f+i,s] for i in range(3)])
    v=panel.matrix("volume")
    before=trailing(v,20)[l,s]
    after=forward(v,3)[f-1,s]
    past_ref=trailing(v,20)[l-3,s]
    past=trailing(v,3)[l,s]
    market_vol=trailing(panel.matrix("ret_1d"),20,"std")[l,s]
    turnover=trailing(panel.matrix("turnover"),20)[l,s]
    ok=correct & ~structural & np.isfinite(after) & np.isfinite(before) & (before>0) & (past_ref>0)
    observed=eligible.loc[ok].copy()
    observed["y"]=(after[ok]>=2*before[ok]).astype(int)
    observed["prior_state"]=(past[ok]>=2*past_ref[ok]).astype(int)
    observed["recent_volume_ratio"]=past[ok]/past_ref[ok]
    observed["volatility"]=market_vol[ok]
    observed["log_turnover"]=np.log1p(turnover[ok])
    quality={"raw_filings":start_rows,"usable_timestamps_and_categories":len(events),
             "unique_symbol_windows":len(eligible),"invalid_or_unverified_identity":int((~correct).sum()),
             "action_windows_among_matched_identities":int((correct&structural).sum()),
             "eligible_outcomes_before_split_embargo":int(ok.sum())}
    return observed,panel.sessions,quality


def split(observed,sessions):
    end1=sessions.searchsorted("2025-07-01")
    end2=sessions.searchsorted("2026-01-01")
    start=observed["earliest"]
    end=observed["latest"]
    final=observed["first"]+2
    return {"train":(start>=pd.Timestamp("2024-02-01"))&(end<pd.Timestamp("2025-07-01"))&(final<end1-5),
            "calibration":(start>=pd.Timestamp("2025-07-01"))&(end<pd.Timestamp("2025-12-01"))&(final<end2-5),
            "test":(start>=pd.Timestamp("2026-01-01"))&(final<len(sessions))}


def threshold_choice(y,p):
    order=np.argsort(p,kind="stable")
    cumulative=np.r_[0,np.cumsum(y[order])]
    grid=np.arange(1,100)/100
    i=np.searchsorted(p[order],grid)
    hits=cumulative[-1]-cumulative[i]
    f1=2*hits/(len(y)-i+y.sum())
    return float(max(range(len(grid)),key=lambda k:(f1[k],-abs(grid[k]-.5)))+1)/100


def model_predictions(frame, train, y):
    numeric=["volatility","log_turnover","recent_volume_ratio","prior_filing_count"]
    imputer=SimpleImputer().fit(frame.loc[train,numeric])
    raw=imputer.transform(frame[numeric])
    numeric=StandardScaler().fit(raw[train]).transform(raw)
    category=frame.category.fillna("").to_numpy().reshape(-1,1)
    cat=OneHotEncoder(handle_unknown="ignore").fit(category[train]).transform(category)
    text=frame.summary.fillna("").str.slice(0,1000).to_numpy()
    voc=TfidfVectorizer(ngram_range=(1,2),min_df=5,max_features=35000,sublinear_tf=True)
    features=voc.fit(text[train]).transform(text)
    meta=sparse.hstack([numeric,cat],format="csr")
    sources={"market_only":numeric[:,:3],"category_and_market":meta,
             "text_and_metadata":sparse.hstack([meta,features],format="csr")}
    predictions={}
    for name,x in sources.items():
        estimator=LogisticRegression(C=1,max_iter=500).fit(x[train],y[train])
        if estimator.n_iter_[0]>=500:
            raise ValueError(f"{name} did not converge")
        predictions[name]=estimator.predict_proba(x)[:,1]
    return predictions


def interval(actual,model,reference,positions):
    _,classes=np.unique(positions,return_inverse=True)
    sums=[np.bincount(classes,weights=(p-actual)**2) for p in (model,reference)]
    n=len(sums[0])
    rng=np.random.default_rng(42)
    starts=rng.integers(0,n-5+1,size=(2000,(n+4)//5))
    chosen=(starts[:,:,None]+np.arange(5)).reshape(2000,-1)[:,:n]
    skill=1-sums[0][chosen].sum(axis=1)/sums[1][chosen].sum(axis=1)
    return np.quantile(skill,[.025,.975]).tolist()


def evaluate():
    frame,sessions,quality=arrays()
    groups={k:m.to_numpy() for k,m in split(frame,sessions).items()}
    train,cal,test=(groups[k] for k in ("train","calibration","test"))
    y=frame.y.to_numpy()
    current=frame.prior_state.to_numpy()
    pred=model_predictions(frame,train,y)
    pred.update(probabilities(y,current,train,np.ones(len(frame),bool)))
    pred["train_prevalence"]=np.full(len(y),y[train].mean())
    stats={}
    for name, p in pred.items():
        cutoff=threshold_choice(y[cal],p[cal])
        label=p[test]>=cutoff
        result=classification(y[test],p[test],current[test],pred["calibrated_persistence"][test])
        changed=y[test]!=current[test]
        result.update(threshold=cutoff, alerts=int(label.sum()), accuracy=float((label==y[test]).mean()),
                      transition_accuracy=float((label[changed]==y[test][changed]).mean()) if changed.any() else None,
                      macro_f1=float(f1_score(y[test],label,average="macro",zero_division=0)),
                      positive_f1=float(f1_score(y[test],label,zero_division=0)))
        stats[name]=result
    model=stats["text_and_metadata"]
    refs={k:v for k,v in stats.items() if k!="text_and_metadata"}
    best_brier=min(refs,key=lambda k:refs[k]["brier"])
    ci=interval(y[test],pred["text_and_metadata"][test],pred[best_brier][test],frame["first"].to_numpy()[test])
    passed=(model["pr_auc"]>=max(v["pr_auc"] for v in refs.values())+.01 and ci[0]>0
            and model["brier"]<min(v["brier"] for v in refs.values())
            and model["positive_f1"]>max(v["positive_f1"] for v in refs.values()))
    spans={}
    for name,mask in groups.items():
        group=frame.loc[mask]
        spans[name]={"rows":len(group),"filing_first":str(group.earliest.min().date()),
                     "filing_last":str(group.latest.max().date()),"outcome_sessions":int(group["first"].nunique()),
                     "last_outcome_end":str(sessions[int(group["first"].max())+2].date()),
                     "event_rate":float(group.y.mean())}
    return dict(passed=bool(passed),split=spans,quality=quality,metrics=stats,
                strongest_brier_baseline=best_brier,paired_brier_skill_95=ci)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    save(parser.parse_args().output,evaluate())
