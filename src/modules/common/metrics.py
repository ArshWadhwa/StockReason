"""Evaluation metrics and fixed-threshold probability calibration."""
import math
import numpy as np
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def f(value):
    return float(value) if np.isfinite(value) else None


def classification(y, probability, current, baseline):
    pred = probability >= .5
    positive = y == 1
    change = y != current
    count = max(1, math.ceil(.05 * len(y)))
    # Row order is fixed. Tied scores therefore have a reproducible top-5% result.
    selected = np.argsort(-probability, kind="stable")[:count]
    brier = np.mean((probability - y) ** 2)
    ref = np.mean((baseline - y) ** 2)
    return dict(rows=len(y), positive_rate=f(positive.mean()), accuracy=f((pred == y).mean()),
                macro_f1=f(f1_score(y, pred, average="macro", zero_division=0)),
                roc_auc=f(roc_auc_score(y, probability)) if np.unique(y).size == 2 else None,
                pr_auc=f(average_precision_score(y, probability)) if positive.any() else None,
                precision_top_5pct=f(positive[selected].mean()),
                recall_top_5pct=f(positive[selected].sum()/positive.sum()) if positive.any() else None,
                brier=f(brier), brier_skill=f(1-brier/ref) if ref else None,
                transition_rows=int(change.sum()),
                transition_accuracy=f((pred[change] == y[change]).mean()) if change.any() else None)


def finite_quantile(values, alpha):
    ordered = np.sort(np.asarray(values)[np.isfinite(values)])
    k = math.ceil((len(ordered)+1)*(1-alpha))
    if k < 1 or k > len(ordered):
        raise ValueError("Insufficient finite calibration observations for nominal coverage")
    return float(ordered[k-1]), k


def probability_fit(score, y, calib, evaluation):
    fit = calib & np.isfinite(score)
    model = LogisticRegression(C=1000).fit(score[fit, None], y[fit])
    return model.predict_proba(score[evaluation, None])[:, 1]


def sampled_pairs(y, predictions, trailing, dates, seed=42, count=1000):
    rng = np.random.default_rng(seed)
    rows = {name: [] for name in predictions}
    for day in np.unique(dates):
        idx = np.flatnonzero(dates == day)
        if len(idx) < 2:
            continue
        aa = rng.integers(len(idx), size=count)
        bb = (aa + rng.integers(1, len(idx), size=count)) % len(idx)
        actual = np.sign(y[idx[aa]] - y[idx[bb]])
        left, right = trailing[idx[aa]], trailing[idx[bb]]
        hard = np.abs(left - right) <= .20 * (left + right) / 2
        comparable = actual != 0
        for name, score in predictions.items():
            ordered = np.sign(score[idx[aa]] - score[idx[bb]])
            correct = np.where(ordered == 0, .5, ordered == actual)
            accuracy = f(correct[comparable].mean()) if comparable.any() else None
            hard_accuracy = f(correct[comparable & hard].mean()) if (comparable & hard).any() else None
            rows[name].append((accuracy, hard_accuracy, f(kendalltau(y[idx], score[idx]).statistic),
                               int(comparable.sum()), int((comparable & hard).sum())))
    keys = ["pairwise_accuracy", "hard_pair_accuracy", "kendall_tau"]
    return {name: {**{key: f(np.mean([row[i] for row in values if row[i] is not None]))
                       if any(row[i] is not None for row in values) else None for i, key in enumerate(keys)},
                   "dates": len(values), "pairs": sum(v[3] for v in values),
                   "hard_pairs": sum(v[4] for v in values)} for name, values in rows.items()}
