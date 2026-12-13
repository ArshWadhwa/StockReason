import numpy as np
from .targets import targets, H
from .features import features
from .baselines import probabilities
from .model import predict
from ..common.data_loader import load
from ..common.regime import evaluate_regime


def evaluate():
    panel = load()
    future, current = targets(panel)
    def baseline(x, labels, fit, test, threshold):
        return probabilities(labels, current >= threshold, fit, test)
    def options(result, test, preds, labels, state, y):
        spike = panel.raw.vol_ratio_20d.to_numpy()[test] >= 2
        breakout = spike & (labels == 0)
        flagged = spike & (preds["model"] < .5)
        result["breakouts"] = dict(realized=int(breakout.sum()), flagged=int(flagged.sum()),
                                   matched=int((flagged & breakout).sum()),
                                   rule="Current volume ratio >= 2 and low forward delivery")
    return evaluate_regime(panel, H, future, current, features(panel), predict, baseline, options=options)
