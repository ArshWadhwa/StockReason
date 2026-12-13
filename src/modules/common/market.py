"""Dated stock and market statistics without implicit missing-value filling."""
import numpy as np

from .data_loader import forward, trailing

TECHNICAL = ("ret_5d", "ret_21d", "rsi_14", "dist_ma20", "log_turnover", "hl_spread",
             "amihud_illiquidity", "vol_ratio_20d", "nifty50_vol_20d")


def returns(panel):
    values = panel.matrix("ret_1d")
    values[0] = np.nan
    values[1:][~panel.present[:-1]] = np.nan
    return values


def endpoint(panel, horizon):
    close = panel.matrix("close")
    result = np.full(close.shape, np.nan, dtype=np.float32)
    result[:-horizon] = close[horizon:] / close[:-horizon] - 1
    return result


def future_vol(panel, horizon):
    return np.sqrt(forward(returns(panel)**2, horizon))


def regression_moments(stock, market, days, future=False):
    window = forward if future else trailing
    # A missing stock or benchmark return invalidates the whole aligned window.
    both = np.isfinite(stock) & np.isfinite(market)
    r = np.where(both, stock.astype(float), np.nan)
    m = np.where(both, market.astype(float), np.nan)
    mu_r, mu_m = window(r, days), window(m, days)
    v_r = window(r*r, days) - mu_r*mu_r
    v_m = window(m*m, days) - mu_m*mu_m
    cov = window(r*m, days) - mu_r*mu_m
    valid = (v_r > 1e-10) & (v_m > 1e-10)
    beta = np.divide(cov, v_m, out=np.full_like(cov, np.nan), where=valid)
    r2 = np.divide(cov*cov, v_m*v_r, out=np.full_like(cov, np.nan), where=valid)
    return beta, np.clip(r2, 0, 1)


def trailing_vol(panel, window):
    return panel.vector(np.sqrt(trailing(returns(panel)**2, window)))


def har_inputs(panel):
    from .har_rv import predictors

    return np.column_stack([panel.vector(x) for x in predictors(returns(panel))])


def risk_features(panel):
    return panel.design(TECHNICAL, {"rv20": trailing_vol(panel, 20), "rv60": trailing_vol(panel, 60)})
