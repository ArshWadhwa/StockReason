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
    return evaluate_regime(panel, H, future, current, features(panel, current), predict, baseline)
