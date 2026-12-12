from src.utils.calendar import get_target_trading_date
import pytest


def test_observed_nifty_calendar_and_unavailable_future():
    assert get_target_trading_date('2024-01-01', 21) == '2024-02-01'
    assert get_target_trading_date('2028-01-01', 21) is None
    with pytest.raises(ValueError):
        get_target_trading_date('2024-01-01junk', 21)
