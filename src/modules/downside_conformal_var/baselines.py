import numpy as np
from scipy.stats import norm


def normal_floor(sigma, horizon, alpha=.10):
    return norm.ppf(alpha) * np.asarray(sigma) * np.sqrt(horizon)
