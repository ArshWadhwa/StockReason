"""Synthetic tape and release-pointer fixtures. Production data is never modified."""

import numpy as np
import pandas as pd


def test_saved_basket_relative_wins_use_known_returns_only():
    from scripts.win_rate_report import evaluate
    dates = pd.bdate_range('2024-01-01', periods=43)
    rows = []
    for i, day in enumerate(dates[:42]):
        for j in range(10):
            rows.append((day, str(j), dates[i + 21] if i < 22 else pd.NaT,
                         j / 100, j, .001))
    frame = pd.DataFrame(rows, columns=[
        'date', 'symbol', 'target_realization_date_21d', 'target_return_nominal_21d',
        'pred_ret_F8_direct_log', 'nifty50_ret_1d',
    ])
    result = evaluate(frame)
    assert result['full']['strategy']['beat_universe_median']['wins'] == 2
    assert result['full']['strategy']['beat_nifty_50']['periods'] == 1
    assert result['liquid']['status'] == 'unavailable'
    assert result == evaluate(frame)
