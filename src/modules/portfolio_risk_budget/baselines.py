import numpy as np


def sample_forecast(trailing, vol60, w):
    correlation = np.corrcoef(trailing, rowvar=False)
    scaled = w * vol60
    return float(np.sqrt(max(0, scaled @ correlation @ scaled)))
