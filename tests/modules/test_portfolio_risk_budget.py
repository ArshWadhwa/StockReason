import numpy as np
import pytest

from src.modules.portfolio_risk_budget.baselines import sample_forecast
from src.modules.portfolio_risk_budget.model import budget, shrink_forecast
from src.modules.portfolio_risk_budget.targets import realized


def test_known_covariance_and_no_missing_constituent_substitution():
    data=np.array([[1,1],[-1,-1],[1,-1],[-1,1]],dtype=float)
    w=np.array([.5,.5])
    expected=1/np.sqrt(2)
    assert realized(data,w)==pytest.approx(expected)
    assert sample_forecast(data,np.ones(2),w)==pytest.approx(expected)
    assert shrink_forecast(data,np.ones(2),w)==pytest.approx(expected)
    data[1,1]=np.nan
    assert np.isnan(realized(data,w))


def test_empirical_budget_uses_finite_sample_rank():
    ratio,order=budget(np.ones(10),np.arange(1,11),.10)
    assert (ratio,order)==(10.,10)
    with pytest.raises(ValueError):
        budget(np.ones(4),np.arange(1,5),.10)


def test_end_to_end_metrics(run_module):
    r = run_module("portfolio_risk_budget")
    assert len(r["groups"]) == 6 and "qlike" in r["groups"]["top_ranked_10"]["metrics"]["model"]
