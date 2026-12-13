from .targets import targets, H
from .features import features
from .baselines import logistic
from .model import predict
from ..common.data_loader import load
from ..common.regime import evaluate_regime


def evaluate():
    panel = load()
    future, current = targets(panel)
    def baseline(x, labels, fit, test, threshold):
        return {"logistic": logistic(x, labels, fit, test)}
    return evaluate_regime(panel, H, future, current, features(panel), predict, baseline)
