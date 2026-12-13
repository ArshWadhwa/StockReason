import numpy as np
from .experiment import dates_for, masks, passes, report_regimes, stride


def evaluate_regime(panel, horizon, y, current, x, model, baseline, cutoff=None, options=None):
    split = masks(panel, horizon, y, current)
    train, test = split["train"], split["test"]
    threshold = float(np.median(y[train])) if cutoff is None else cutoff
    labels, state = (y >= threshold).astype(int), (current >= threshold).astype(int)
    fit = stride(panel, train)
    preds = {"model": model(x, labels, fit, test), "persistence": state[test]}
    preds.update(baseline(x, labels, fit, test, threshold))
    cohort = np.ones(test.sum(), bool)
    scores = report_regimes(labels[test], state[test], preds, cohort)
    result = dict(threshold=threshold, split={key: dates_for(panel, m) for key, m in split.items()},
                  train_fit_rows=int(fit.sum()), metrics=scores, passed=passes(scores))
    if options:
        options(result, test, preds, labels[test], state[test], y[test])
    return result
