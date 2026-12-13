import numpy as np
from ..common.data_loader import trailing
from ..common.market import returns as aligned_returns

FIELDS = ("log_turnover", "turnover_ratio_20d", "amihud_illiquidity", "hl_spread",
          "vol_20d", "vol_60d", "vol_ratio_20d", "cross_sec_turnover_pctile",
          "cross_sec_volume_pctile")


def features(panel):
    returns = aligned_returns(panel)
    zeros = np.where(np.isfinite(returns), returns == 0, np.nan)
    return panel.design(FIELDS, {"zero_return_21d": panel.vector(trailing(zeros, 21))})
