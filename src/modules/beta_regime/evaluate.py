from .targets import targets, H
from .features import features
from .model import predict
from ..common.data_loader import load
from ..common.regime import evaluate_regime
from ..common.experiment import passes, report_regimes


def evaluate():
    panel = load()
    future, current = targets(panel)
    x, shrunk = features(panel, current)
    def baseline(x, labels, fit, test, threshold):
        return {"vasicek": (shrunk[test] >= threshold).astype(float)}
    def options(result, test, preds, labels, state, y):
        liquid = panel.vector(panel.liquid())[test]
        result["liquid"] = report_regimes(labels, state, preds, liquid)
        result["tails"] = report_regimes(labels, state, preds, (y < .8) | (y > 1.2))
        result["liquid_tails"] = report_regimes(labels, state, preds, liquid & ((y < .8) | (y > 1.2)))
        result["passed"] = result["passed"] and passes(result["liquid"])
        for key in ("metrics", "liquid", "tails", "liquid_tails"):
            metrics = result[key]
            loss = metrics["vasicek"]["brier"]
            metrics["model"]["brier_skill_vs_vasicek"] = (
                1 - metrics["model"]["brier"] / loss if loss else None)

    return evaluate_regime(panel, H, future, current, x, predict, baseline, cutoff=1.0, options=options)
