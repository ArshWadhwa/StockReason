import numpy as np
from sklearn.covariance import LedoitWolf

from ..common.metrics import finite_quantile


def shrink_forecast(trailing, individual, weights):
    covariance = LedoitWolf().fit(trailing).covariance_
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(scale, scale)
    scaled = weights * individual
    return float(np.sqrt(max(0, scaled @ correlation @ scaled)))


def budget(predicted, actual, alpha):
    # Multiplicative band on comparable portfolio volatility.
    ratio, order = finite_quantile(actual / np.maximum(predicted, 1e-8), alpha)
    return ratio, order
