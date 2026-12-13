from collections import defaultdict

import numpy as np
from src.risk.volatility import compute_normalized_qlike_loss

from .baselines import sample_forecast
from .features import signals
from .model import budget, shrink_forecast
from .targets import H, realized
from ..common.data_loader import load
from ..common.experiment import continuous_events
from ..common.splits import split_masks
from ..common.market import returns as aligned_returns


def losses(actual, forecast):
    error = forecast - actual
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error**2).mean())),
                qlike=float(compute_normalized_qlike_loss(actual**2, forecast**2).mean()))


def simulations(panel, model, scores, vol60):
    rng = np.random.default_rng(42)
    returns = aligned_returns(panel)
    liquid = panel.liquid()
    matrices = []
    for arr in (model, scores, vol60):
        matrix = np.full(panel.shape, np.nan, np.float32)
        matrix[panel.day,panel.stock] = arr
        matrices.append(matrix)
    model, scores, vol60 = matrices
    results = defaultdict(list)
    for group, mask in split_masks(panel.sessions,H).items():
        days = np.flatnonzero(mask)
        if group == "train":
            days = days[(days>=127) & (panel.sessions[days] >= "2018-01-01")]
        for t in days[::H]:
            if t < 126:
                continue
            past, future = returns[t-126:t+1], returns[t+1:t+H+1]
            eligible = np.flatnonzero(liquid[t] & np.isfinite(past).all(axis=0)
                                      & (past.std(axis=0) > 0)
                                      & np.isfinite(model[t]) & np.isfinite(scores[t]) & np.isfinite(vol60[t]))
            if len(eligible)<25:
                continue
            ranked = eligible[np.argsort(-scores[t,eligible], kind="stable")]
            for n in (10,15,25):
                for rule, ids in (("random_equal_weight",rng.choice(eligible,n,replace=False)),
                                  ("top_ranked",ranked[:n])):
                    w = np.full(n,1/n)
                    actual = realized(future[:,ids],w)
                    if not np.isfinite(actual):
                        results[(group,"missing")].append((str(panel.sessions[t].date()),rule,n))
                        continue
                    trail = past[:,ids]
                    forecasts = (shrink_forecast(trail,model[t,ids],w),
                                 sample_forecast(trail,vol60[t,ids],w),
                                 realized(trail,w))
                    single = np.mean(np.abs(model[t,ids]-np.sqrt(np.mean(future[:,ids]**2,axis=0))))
                    results[(group,"observed")].append((str(panel.sessions[t].date()),rule,n,actual,
                                                         *forecasts,float(single)))
    return results


def evaluate():
    panel = load()
    rows = simulations(panel,*signals(panel))
    keys = ("actual","model","sample","naive","single_error")
    groups = {}
    for rule in ("random_equal_weight","top_ranked"):
        for size in (10,15,25):
            parts = {split: np.asarray([r[3:] for r in rows[(split,"observed")]
                                        if r[1:3]==(rule,size)]) for split in ("train","calibration","test")}
            test, cal = parts["test"],parts["calibration"]
            obs, model,sample,naive,single = test.T
            metrics = {name: losses(obs, pred) for name,pred in zip(keys[1:4],(model,sample,naive))}
            for i,name in enumerate(keys[1:4],1):
                metrics[name]["budgets"]={}
                for alpha in (.15,.10):
                    try:
                        ratio,order=budget(cal[:,i],cal[:,0],alpha)
                    except ValueError:
                        metrics[name]["budgets"][str(round(1-alpha,2))] = dict(coverage=None,
                            reason="Too few complete calibration windows for this nominal level")
                        continue
                    limit=test[:,i]*ratio
                    metrics[name]["budgets"][str(round(1-alpha,2))] = dict(
                        coverage=float((obs<=limit).mean()), mean_limit=float(limit.mean()),order=order)
            joined=np.concatenate(list(parts.values()))
            positions=np.arange(len(joined))
            train=positions<len(parts["train"])
            calibration=(~train)&(positions<len(parts["train"])+len(cal))
            event=continuous_events(joined[:,0], joined[:,3],
                                    {k:joined[:,i] for i,k in enumerate(keys[1:4],1)}, train,calibration,
                                    (~train)&(~calibration))
            actuals=metrics["model"]
            cov = actuals["budgets"]["0.9"]["coverage"]
            passed=(cov is not None and .85<=cov<=.92
                    and all(actuals[k]<min(metrics["sample"][k],metrics["naive"][k])
                            for k in ("mae","rmse","qlike"))
                    and event["metrics"]["model"]["brier_skill"]>0
                    and event["metrics"]["model"]["transition_accuracy"]>0)
            groups[f"{rule}_{size}"] = dict(passed=bool(passed), n=len(test), calibration_n=len(cal),
                                            omitted=int(sum(r[1:3]==(rule,size) for r in rows[("test","missing")])),
                                            metrics=metrics, mean_single_stock_absolute_error=float(single.mean()),
                                            high_risk_event=event)
    return dict(passed=all(g["passed"] for g in groups.values()), groups=groups,
                windows={split: sorted({row[0] for row in rows[(split,"observed")]+rows[(split,"missing")]})
                         for split in ("train","calibration","test")})
