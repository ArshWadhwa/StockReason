import numpy as np
from ..common.market import endpoint, future_vol

H = 21


def drawdown(close, days=H):
    """Largest peak-to-trough loss strictly inside the forward window."""
    size = len(close) - days
    peak = close[1:size+1].copy()
    worst = np.zeros_like(peak)
    for step in range(2, days+1):
        lag = close[step:step+size]
        peak = np.maximum(peak, lag)
        worst = np.maximum(worst, 1-lag/peak)
    output = np.full(close.shape, np.nan, dtype=np.float32)
    output[:size] = worst
    return output


def targets(panel):
    return tuple(panel.vector(a) for a in (future_vol(panel, H), endpoint(panel, H),
                                          drawdown(panel.matrix("close"))))
