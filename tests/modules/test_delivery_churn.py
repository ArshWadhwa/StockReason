import numpy as np

from src.modules.delivery_churn.baselines import probabilities
from src.modules.delivery_churn.targets import targets


def test_delivery_forward_excludes_current_day(aligned_panel):
    actual, current = targets(aligned_panel)
    aligned_panel.raw.loc[25,"delivery_pct"] = 99
    changed, trailing = targets(aligned_panel)
    assert changed[25] == actual[25] and trailing[25] > current[25]


def test_persistence_calibration_uses_only_fit_rows():
    labels, state = np.array([0,0,1,1,1]), np.array([0,0,1,1,0])
    fit = np.array([1,1,1,1,0],bool)
    assert probabilities(labels,state,fit,~fit)["calibrated_persistence"][0] == .25


def test_end_to_end_metrics(run_module):
    r = run_module("delivery_churn")
    assert "breakouts" in r and "brier_skill" in r["metrics"]["model"]
