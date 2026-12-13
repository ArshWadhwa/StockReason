import numpy as np

from src.modules.factor_r2_regime.targets import targets


def test_market_r_squared_perfect_and_target_boundary(aligned_panel):
    y,x=targets(aligned_panel)
    np.testing.assert_allclose([y[70],x[70]],1,rtol=1e-6)
    aligned_panel.raw.loc[70,"ret_1d"] = .4
    future,current=targets(aligned_panel)
    assert future[70]==y[70] and current[70]<x[70]


def test_end_to_end_metrics(run_module):
    r = run_module("factor_r2_regime")
    assert "transition_accuracy" in r["metrics"]["model"]
