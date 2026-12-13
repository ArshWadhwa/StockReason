import numpy as np

from src.modules.liquidity_regime.targets import composite, targets


def test_liquidity_uses_future_and_trailing_independently(aligned_panel):
    y,x = targets(aligned_panel)
    i = 25
    raw = aligned_panel.raw
    np.testing.assert_allclose(y[i],composite(raw.amihud_illiquidity.iloc[i+1:i+22].mean(), .02))
    raw.loc[i,"amihud_illiquidity"] = 5
    changed, trailing = targets(aligned_panel)
    assert changed[i] == y[i] and trailing[i] > x[i]


def test_end_to_end_metrics(run_module):
    r = run_module("liquidity_regime")
    assert set(r["metrics"]) == {"model", "persistence", "logistic"}
