from api.data_hub import StockReasonDataHub


def test_dashboard_backtest_has_no_unverified_metrics():
    result = StockReasonDataHub().get_backtest()
    assert result['status'] == 'unavailable'
    assert result['strategy_metrics'] is None
    assert result['benchmark_metrics'] is None
    assert result['equity_curve'] == result['confidence_calibration'] == []
