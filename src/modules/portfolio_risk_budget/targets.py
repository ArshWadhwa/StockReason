import numpy as np

H = 21


def realized(returns, weights):
    # A complete observation is required, with no replacement after formation.
    if not len(returns) or not np.isfinite(returns).all():
        return np.nan
    return float(np.sqrt(np.mean((returns @ weights)**2)))
