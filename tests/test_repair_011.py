import pandas as pd
import numpy as np


def test_exit_provenance_counts_and_extreme_sensitivity():
    from src.evaluation.exit_provenance import audit_exits, excluding_extreme
    frame = pd.DataFrame({'execution_return': [np.nan, 2.0, -.6, .02],
                          'target_return_nominal_21d': [0, 1.0, -.50, .03]})
    result = audit_exits(frame)
    assert result['unknown_execution_proceeds'] == 1
    assert result['nominal_gain_at_least_100_pct'] == 1
    assert result['nominal_loss_at_least_50_pct'] == 1
    assert excluding_extreme(frame).execution_return.isna().sum() == 3
