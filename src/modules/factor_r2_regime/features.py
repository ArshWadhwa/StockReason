from ..common.market import regression_moments, returns

FIELDS = ("vol_20d", "vol_60d", "nifty50_vol_20d", "market_breadth_pct_up", "log_turnover",
          "amihud_illiquidity", "cross_sec_turnover_pctile")


def features(panel, current):
    stock, market = returns(panel), panel.market()
    values = {f"r2_{n}": panel.vector(regression_moments(stock, market, n)[1]) for n in (20, 120)}
    values["beta_60"] = panel.vector(regression_moments(stock, market, 60)[0])
    values["r2_60"] = current
    return panel.design(FIELDS, values)
