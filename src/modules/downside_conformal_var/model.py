from ..common.metrics import finite_quantile
from ..common.model import regress


def conformal_floor(prediction, actual, calibration, alpha=.10):
    correction, order = finite_quantile((prediction - actual)[calibration], alpha)
    return prediction - correction, correction, order


def predict(x, y, fit, evaluation):
    return regress(x, y, fit, evaluation, quantile=True)
