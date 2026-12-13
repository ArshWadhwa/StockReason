import numpy as np

from src.modules.beta_regime.baselines import shrink
from src.modules.beta_regime.targets import targets


def test_forward_beta_and_persistence(aligned_panel):
    future,current=targets(aligned_panel)
    np.testing.assert_allclose([future[70],current[70]],1.5,rtol=1e-6)
    aligned_panel.raw.loc[70,"ret_1d"] = .25
    f,c=targets(aligned_panel)
    assert f[70]==future[70] and c[70]!=current[70]


def test_beta_shrinkage_pulls_toward_current_mean():
    beta=np.array([[.5,1.5]])
    np.testing.assert_allclose(shrink(beta,np.array([[-.5,2.5]])),[[1,1]])


def test_end_to_end_metrics(run_module):
    r = run_module("beta_regime")
    assert "brier_skill_vs_vasicek" in r["liquid"]["model"] and "tails" in r
