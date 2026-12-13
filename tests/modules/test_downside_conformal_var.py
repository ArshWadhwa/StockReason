import numpy as np
import pytest

from src.modules.downside_conformal_var.baselines import normal_floor
from src.modules.downside_conformal_var.evaluate import coverage
from src.modules.downside_conformal_var.model import conformal_floor
from src.modules.downside_conformal_var.targets import targets
from src.modules.common.har_rv import fit_har


def test_one_sided_finite_sample_rank_and_quartiles():
    y = np.arange(10.)/100
    pred = np.repeat(.09,10)
    floor, delta, order = conformal_floor(pred,y,np.ones(10,bool))
    assert order == 10 and delta == .09 and (floor == 0).all()
    stats = coverage(y,floor,np.arange(10),[2,5,8])
    assert stats["coverage"] == 1
    assert [q["rows"] for q in stats["quartiles"].values()] == [2,3,3,2]


def test_return_formula_and_parametric_baselines(aligned_panel):
    price = aligned_panel.raw.close.to_numpy()
    assert targets(aligned_panel)[5] == pytest.approx(price[26]/price[5]-1, abs=1e-7)
    vol = fit_har(np.ones((12,3)),np.full(12,.02),np.arange(12)<8)
    np.testing.assert_allclose(vol,.02)
    assert normal_floor(.02,21) == pytest.approx(-1.2815515655*.02*np.sqrt(21))


def test_end_to_end_metrics(run_module):
    r = run_module("downside_conformal_var")
    assert len(r["metrics"]["model"]["quartiles"]) == 4 and "downside_event" in r
