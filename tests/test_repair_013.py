import numpy as np
import pandas as pd
from src.evaluation.walk_forward import simulate_portfolios, portfolio_metrics


def test_short_liability_grows_and_unavailable_leg_stays_cash():
    day = pd.Timestamp('2024-01-01')
    later = pd.Timestamp('2024-02-01')
    result = simulate_portfolios([(day, pd.Series({'X': np.nan}), pd.Series({'A': .20, 'B': 0.0}))],
                                 scheduled=[day, later])
    assert np.isclose(result.short_largest_notional_share.iloc[0], 6/11)
    assert result.long_filled.iloc[0] == 0
    assert result.long_net.iloc[0] == 0.0
    assert portfolio_metrics(result, 'long')['periods'] == 2
