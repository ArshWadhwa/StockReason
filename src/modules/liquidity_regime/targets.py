import numpy as np
from ..common.data_loader import forward, trailing

H = 21


def composite(impact, spread):
    return np.log1p(impact) + np.log1p(100 * spread)


def targets(panel):
    impact, spread = panel.matrix("amihud_illiquidity"), panel.matrix("hl_spread")
    return tuple(panel.vector(composite(window(impact, H), window(spread, H)))
                 for window in (forward, trailing))
