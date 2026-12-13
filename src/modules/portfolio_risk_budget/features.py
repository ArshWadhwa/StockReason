import numpy as np

from ..common.market import har_inputs, trailing_vol, future_vol
from ..common.har_rv import fit_har
from ..common.experiment import masks, stride
from .targets import H


def signals(panel):
    stock_risk = panel.vector(future_vol(panel,H))
    har = har_inputs(panel)
    train = stride(panel, masks(panel, H, stock_risk)["train"])
    fit = fit_har(har, stock_risk, train)
    score = panel.raw.ret_21d.to_numpy(dtype=np.float32)
    return fit, score, trailing_vol(panel, 60)
