import numpy as np
import pandas as pd
import pytest

from src.modules.common.data_loader import forward
from src.modules.common.metrics import classification
from src.modules.common.splits import split_masks


@pytest.mark.parametrize("horizon", [21,60])
def test_full_trading_session_embargo(horizon):
    dates = pd.bdate_range("2021-01-01", "2025-05-01")
    masks = split_masks(dates, horizon)
    for earlier,later in (("train","calibration"),("calibration","test")):
        last = np.flatnonzero(masks[earlier])[-1]
        first = np.flatnonzero(masks[later])[0]
        assert first-last-1==horizon
        assert dates[last+horizon] < dates[first]
    assert not masks["test"][-horizon:].any()


def test_forward_uses_neither_t_nor_gap():
    v = np.arange(8,dtype=float)[:,None]
    assert forward(v, 3)[1,0] == 3
    v[1] = 100
    assert forward(v, 3)[1,0] == 3
    v[2] = np.nan
    assert np.isnan(forward(v, 3)[1,0])


def test_anti_cheese_metrics_and_transitions():
    y = np.array([0,1,0,1])
    past = np.array([0,0,1,1])
    stats = classification(y, np.array([.1,.9,.2,.8]), past, past)
    assert stats["accuracy"] == stats["macro_f1"] == stats["roc_auc"] == stats["pr_auc"] == 1
    assert stats["transition_accuracy"] == 1 and stats["transition_rows"] == 2
    assert stats["precision_top_5pct"] == 1 and stats["recall_top_5pct"] == .5
    assert stats["brier_skill"] > .9
