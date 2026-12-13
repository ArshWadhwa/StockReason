"""Common matched-row, fixed split evaluation."""
import numpy as np

from .metrics import classification, probability_fit
from .splits import split_masks


def masks(panel, horizon, *vectors):
    valid = np.ones(len(panel.day), dtype=bool)
    for vector in vectors:
        valid &= np.isfinite(vector)
    return {name: mask[panel.day] & valid for name, mask in split_masks(panel.sessions, horizon).items()}


def stride(panel, mask, step=5):
    return mask & (panel.day % step == 0)


def report_regimes(y, current, predictions, selector):
    base = current[selector]
    return {name: classification(y[selector], probability[selector], base, base)
            for name, probability in predictions.items()}


def passes(result):
    model = result["model"]
    baseline = [value for key, value in result.items() if key != "model"]
    return all(model["brier"] < other["brier"] and model["accuracy"] >= other["accuracy"]
               and (model["transition_accuracy"] or 0) > (other["transition_accuracy"] or 0)
               for other in baseline)


def continuous_events(y, present, forecasts, train, calibration, evaluation, threshold=None, low=False):
    """Brier and regime flips for a common event across all continuous forecasts."""
    threshold = float(np.median(y[train])) if threshold is None else float(threshold)
    event = np.less if low else np.greater_equal
    yb, current = event(y, threshold).astype(int), event(present, threshold).astype(int)
    preds = {"persistence": current[evaluation]}
    for key, pred in forecasts.items():
        preds[key] = probability_fit(pred, yb, calibration, evaluation)
    return dict(threshold=threshold, metrics=report_regimes(yb[evaluation], current[evaluation],
                                                           preds, np.ones(evaluation.sum(), bool)))


def dates_for(panel, mask):
    dates = panel.sessions[panel.day[mask]]
    return dict(rows=int(mask.sum()), sessions=int(dates.nunique()),
                first=str(dates.min().date()), last=str(dates.max().date()))
