import pandas as pd
import numpy as np
from src.risk.volatility import compute_forward_realized_variance
from src.risk.intervals import SplitConformalIntervalEngine


def test_variance_has_full_forward_horizon():
    data = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=60),
                         'symbol': 'X', 'ret_1d': .01})
    variance = compute_forward_realized_variance(data)
    assert variance.iloc[-21:].isna().all()
    assert np.isclose(variance.iloc[-22], .0252)


def test_conformal_uses_exact_one_based_order_statistic():
    engine = SplitConformalIntervalEngine([.8])
    engine.fit_calibration(np.arange(1., 61.), np.zeros(60))
    assert engine.calibrated_quantiles[.8] == 49.
