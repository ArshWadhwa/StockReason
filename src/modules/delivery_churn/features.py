import numpy as np
import pandas as pd
from ..common.data_loader import trailing

FIELDS = ("delivery_pct", "abnormal_delivery_ratio", "delivery_pct_spread", "vol_ratio_20d",
          "turnover_ratio_20d", "hl_spread", "ret_5d", "ret_21d", "vol_20d")


def features(panel):
    delivery = panel.matrix("delivery_pct")
    delivery[delivery <= 0] = np.nan
    extra = {f"delivery_{stat}_{days}": panel.vector(trailing(delivery, days, stat))
             for days in (5, 20, 60) for stat in ("mean", "std")}
    extra["rank_delivery_pct"] = panel.vector(pd.DataFrame(delivery).rank(axis=1, pct=True).to_numpy())
    return panel.design(FIELDS, extra)
