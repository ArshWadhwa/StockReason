"""Frozen overnight gap benchmark. Run from the StockReason root."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.modules.common.cli import save
from src.modules.common.data_loader import PANEL, Panel, trailing
from src.modules.common.experiment import dates_for, masks, stride
from src.modules.common.metrics import classification
from src.modules.common.model import classifier
from src.modules.delivery_churn.baselines import probabilities

THRESHOLDS = np.arange(5, 96) / 100


def get_panel():
    keys = pd.read_parquet(PANEL, columns=["date", "symbol"])
    vendor = ROOT / "data/indian-markets"
    fields = ["date", "symbol", "isin", "open", "prev_close", "close", "high", "low", "turnover"]
    books = [pd.read_parquet(path, columns=fields, filters=[("series", "==", "EQ")])
             for path in sorted((vendor / "nse").glob("year=*/nse_*.parquet"))]
    bars = pd.concat(books, ignore_index=True)
    bars["date"] = pd.to_datetime(bars.date)
    # Validate the canonical matched keys rather than assuming the vendor's other
    # listed symbols share the same availability and identity.
    observed = bars.merge(keys, on=["date", "symbol"], how="inner", validate="many_to_one")
    if observed.duplicated(["date", "symbol"]).any():
        raise ValueError("Vendor has multiple EQ observations on a canonical key")
    actions = pd.concat([pd.read_parquet(path, columns=["ex_date", "symbol"])
                         for path in sorted((vendor / "actions").glob("nse_*.parquet"))])
    actions = actions.rename(columns={"ex_date": "date"}).dropna().drop_duplicates()
    actions["date"] = pd.to_datetime(actions.date)
    observed = observed.merge(actions.assign(action=1), on=["date", "symbol"], how="left", validate="one_to_one")
    # Retain absent quote dates as missing for the calendar and gap alignment.
    return Panel(keys.merge(observed, on=["date", "symbol"], how="left", validate="one_to_one"))


def features_targets(panel):
    op, prev = panel.matrix("open"), panel.matrix("prev_close")
    actions = panel.matrix("action") == 1
    identity = np.zeros(panel.shape, dtype=np.int32)
    identity[panel.day, panel.stock] = pd.factorize(panel.raw["isin"].replace("", pd.NA))[0] + 1
    same = np.zeros(panel.shape, dtype=bool)
    same[1:] = (identity[1:] == identity[:-1]) & (identity[1:] > 0)
    quoted = (op > 0) & (prev > 0)
    raw = np.divide(op, prev, out=np.full_like(op, np.nan), where=quoted) - 1
    gap = np.where(same & ~actions, raw, np.nan)
    next_gap = np.full(panel.shape, np.nan, dtype=np.float32)
    next_gap[:-1] = gap[1:]
    event = np.where(np.isfinite(gap), gap <= -.02, np.nan)
    raw_turnover = panel.matrix("turnover")
    q = panel.vector
    extra = {"gap": q(gap), "close_vs_previous": q(panel.matrix("close")/prev-1),
             "day_range": q((panel.matrix("high")-panel.matrix("low"))/prev),
             "log_turnover":q(np.log1p(raw_turnover)),
             "turnover_ratio":q(raw_turnover/np.maximum(trailing(raw_turnover,20),1))}
    for days in (5,20,60):
        extra[f"abs_gap_{days}"] = q(trailing(np.abs(gap), days))
        extra[f"frequency_{days}"] = q(trailing(event, days))
    report = {"panel_rows":len(panel.raw), "quoted_rows":int(quoted.sum()), "action_quoted_rows":int((quoted&actions).sum()),
              "invalid_adjacent_identity_quoted_rows":int((quoted&~same).sum()),
              "valid_opening_gaps":int(np.isfinite(gap).sum())}
    return q(next_gap), q(event), panel.design([], extra), report


def evaluation():
    panel = get_panel()
    future, current, x, quality = features_targets(panel)
    split = masks(panel, 1, future, current)
    train, cal, test = [split[k] for k in ("train","calibration","test")]
    fit = stride(panel, train)
    actual = (future <= -.02).astype(int)
    model = classifier(x, actual, fit, cal|test)
    logit = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=300))
    logit.fit(x.loc[fit], actual[fit])
    logistic = logit.predict_proba(x.loc[cal|test])[:,1]
    state = current == 1
    calibrated = probabilities(actual,state,fit,cal|test)["calibrated_persistence"]
    forecasts = {"model":model, "logistic":logistic, "calibrated_persistence":calibrated,
                 "train_prevalence":np.full((cal|test).sum(),actual[fit].mean())}
    in_cal = cal[cal|test]
    truth = actual[test]
    results = {}
    for name, prob in forecasts.items():
        if name in {"model", "logistic"}:
            thresholds = THRESHOLDS
        else:
            thresholds = np.unique(np.r_[0.0, .5, prob[in_cal], 1.0])
        threshold = max(thresholds, key=lambda t: (f1_score(actual[cal],prob[in_cal]>=t,zero_division=0),-abs(t-.5)))
        held = prob[~in_cal]
        score = classification(truth, held, state[test], calibrated[~in_cal])
        alert = held >= threshold
        # Standard threshold-free measures come from the raw probabilities.
        # Threshold-based measures use the alert rule selected in calibration.
        previous = state[test]
        onset = ~previous & (truth==1)
        recovery = previous & (truth==0)
        score.update(threshold=float(threshold), alerts=int(alert.sum()),
                     accuracy=float((alert==truth).mean()),
                     f1=float(f1_score(truth,alert,zero_division=0)),
                     macro_f1=float(f1_score(truth,alert,average="macro",zero_division=0)),
                     transition_accuracy=float((alert[truth!=previous]==truth[truth!=previous]).mean()),
                     onset_recall=float(alert[onset].mean()), recovery_recall=float((~alert[recovery]).mean()))
        results[name]=score
    fitted=results["model"]
    baseline=[v for k,v in results.items() if k!="model"]
    passed=(fitted["pr_auc"]>=max(v["pr_auc"] for v in baseline)+.01
            and fitted["brier"]<min(v["brier"] for v in baseline)
            and fitted["f1"]>max(v["f1"] for v in baseline) and fitted["onset_recall"]>0)
    return dict(passed=bool(passed), split={k:dates_for(panel,v) for k,v in split.items()},
                fit_rows=int(fit.sum()), quality=quality, event_cutoff=-.02, metrics=results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    save(parser.parse_args().output,evaluation())
