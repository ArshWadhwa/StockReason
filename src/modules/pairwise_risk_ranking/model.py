import numpy as np
from ..common.model import regress


def predict(features, target, fit, evaluation, positive=False):
    y = np.log(np.maximum(target, 1e-5)) if positive else target
    values = regress(features, y, fit, evaluation)
    return np.exp(values) if positive else values
