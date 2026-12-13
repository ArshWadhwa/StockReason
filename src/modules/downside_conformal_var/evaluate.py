import numpy as np

from src.risk.intervals import compute_pinball_loss
from .baselines import normal_floor
from .features import features
from .model import conformal_floor, predict
from .targets import H, targets
from ..common.data_loader import load
from ..common.experiment import continuous_events, dates_for, masks, stride
from ..common.har_rv import fit_har
from ..common.market import future_vol, har_inputs, trailing_vol


def coverage(y, floor, trailing, limits):
    groups = np.searchsorted(limits, trailing, side="right")
    width = np.maximum(-floor, 0)
    return dict(coverage=float((y >= floor).mean()), pinball=compute_pinball_loss(y, floor, .10),
                mean_floor_width=float(width.mean()), median_floor_width=float(np.median(width)),
                quartiles={f"Q{k+1}": {"rows": int((groups == k).sum()),
                                      "coverage": float((y[groups == k] >= floor[groups == k]).mean())}
                           for k in range(4)})


def evaluate():
    panel = load()
    y, vol60 = targets(panel), trailing_vol(panel, 60)
    har_x = har_inputs(panel)
    future = panel.vector(future_vol(panel, H))
    split = masks(panel, H, y, vol60, future, *har_x.T)
    train, cal, test = [split[key] for key in ("train", "calibration", "test")]
    fit = stride(panel, train)
    sigma = fit_har(har_x, future, fit)
    pred = predict(features(panel), y, fit, cal | test)
    floor, correction, order = conformal_floor(pred, y, cal)
    forecasts = {"model": floor, "har_normal": normal_floor(sigma, H), "vol60_normal": normal_floor(vol60, H)}
    limits = np.quantile(vol60[train], [.25, .5, .75])
    metrics = {name: coverage(y[test], q[test], vol60[test], limits) for name, q in forecasts.items()}
    model, har, trailing = (metrics[key] for key in forecasts)
    past = panel.vector(panel.matrix("close") / np.roll(panel.matrix("close"), H, axis=0) - 1)
    events = continuous_events(y, past, forecasts, train, cal, test,
                               threshold=np.quantile(y[train], .10), low=True)
    model_event = events["metrics"]["model"]
    passed = (.89 <= model["coverage"] <= .91
              and all(.85 <= q["coverage"] <= .95 for q in model["quartiles"].values())
              and model["pinball"] < min(har["pinball"], trailing["pinball"])
              and model["mean_floor_width"] <= har["mean_floor_width"]
              and model_event["brier_skill"] > 0 and model_event["transition_accuracy"] > 0)
    return dict(passed=bool(passed), nominal=.90, correction=correction, calibration_order=order,
                split={key: dates_for(panel, m) for key, m in split.items()},
                train_fit_rows=int(fit.sum()), vol_quartiles=limits.tolist(), metrics=metrics,
                downside_event=events)
