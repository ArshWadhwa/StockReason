import numpy as np
from .baselines import shrink
from ..common.market import regression_moments, returns

FIELDS = ("vol_20d", "vol_60d", "nifty50_vol_20d", "log_turnover",
          "amihud_illiquidity", "excess_ret_market_21d")


def features(panel, current):
    stock, market = returns(panel), panel.market()
    features = {f"beta_{days}": regression_moments(stock, market, days)[0] for days in (20, 120)}
    beta60 = np.full(panel.shape, np.nan, dtype=np.float32)
    beta60[panel.day, panel.stock] = current
    baseline = panel.vector(shrink(beta60, features["beta_20"]))
    result = panel.design(FIELDS, {name: panel.vector(x) for name, x in features.items()})
    result["beta_60"], result["beta_vasicek"] = current, baseline
    return result, baseline
