import numpy as np
import pytest

from src.modules.common.metrics import sampled_pairs
from src.modules.pairwise_risk_ranking.targets import drawdown, targets


def test_adverse_window_has_no_current_peak():
    close=np.array([[200],[100],[110],[99],[101]],dtype=float)
    assert drawdown(close,3)[0,0]==pytest.approx(.10)


def test_vol_target_and_ranker_metrics(aligned_panel):
    y,_,_=targets(aligned_panel)
    future=aligned_panel.raw.ret_1d.to_numpy()[31:52]
    assert y[30] == pytest.approx(np.sqrt(np.mean(future**2)))
    actual=np.arange(20)
    report=sampled_pairs(actual,{"model":actual,"inverse":-actual},
                         np.ones(20),np.zeros(20))
    assert report["model"]["pairwise_accuracy"]==report["model"]["hard_pair_accuracy"]==1
    assert report["inverse"]["pairwise_accuracy"]==0
    assert report["model"]["kendall_tau"]==pytest.approx(1)


def test_end_to_end_metrics(run_module):
    r = run_module("pairwise_risk_ranking")
    assert "return_metrics" in r and "hard_pair_accuracy" in r["risk_metrics"]["model"]
