import numpy as np

from .baselines import forecasts
from .features import features
from .model import predict
from .targets import targets, H
from ..common.data_loader import load
from ..common.experiment import continuous_events, dates_for, masks, stride
from ..common.market import har_inputs, trailing_vol
from ..common.metrics import sampled_pairs


def evaluate():
    panel = load()
    risk, ret, adverse = targets(panel)
    har = har_inputs(panel)
    v60, v20 = trailing_vol(panel, 60), trailing_vol(panel, 20)
    split = masks(panel, H, risk, ret, adverse, v60, v20, *har.T)
    train, cal, test = [split[key] for key in ("train", "calibration", "test")]
    fit = stride(panel, train)
    x = features(panel)
    refs = forecasts(panel, har, risk, fit)
    prediction = predict(x, risk, fit, cal | test, positive=True)
    risk_forecasts = {"model": prediction, **refs}
    comparisons = sampled_pairs(risk[test], {k: v[test] for k,v in risk_forecasts.items()},
                                v60[test], panel.day[test])
    actual_return = predict(x, ret, fit, test)
    contrast = sampled_pairs(ret[test], {"return_model": actual_return[test]}, v60[test], panel.day[test])
    adverse_model = predict(x, adverse, fit, test, positive=True)
    secondary = sampled_pairs(adverse[test], {"drawdown_model": adverse_model[test],
                                               **{k:v[test] for k,v in refs.items()}},
                              v60[test], panel.day[test])
    diagnostics = continuous_events(risk, v60, risk_forecasts, train, cal, test)
    event = diagnostics["metrics"]["model"]
    model = comparisons["model"]
    passed = all(model[key] > max(comparisons[k][key] for k in refs)
                 for key in ("pairwise_accuracy", "hard_pair_accuracy", "kendall_tau"))
    passed = passed and event["brier_skill"] > 0 and event["transition_accuracy"] > 0
    return dict(passed=bool(passed), split={key: dates_for(panel,m) for key,m in split.items()},
                train_fit_rows=int(fit.sum()), risk_metrics=comparisons, return_metrics=contrast,
                drawdown_metrics=secondary, high_risk_event=diagnostics)
