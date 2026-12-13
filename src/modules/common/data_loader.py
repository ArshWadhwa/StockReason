"""Load only dated inputs requested by a benchmark."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "data/processed/canonical_panel.parquet"
FILE = {"ret_1d", "close", "turnover", "nifty50_ret_1d", "market_breadth_pct_up",
        "log_turnover", "turnover_ratio_20d", "amihud_illiquidity", "hl_spread",
        "vol_20d", "vol_60d", "vol_ratio_20d", "cross_sec_turnover_pctile",
        "cross_sec_volume_pctile", "delivery_pct", "abnormal_delivery_ratio",
        "delivery_pct_spread", "excess_ret_market_21d", "ret_5d", "ret_21d", "nifty50_vol_20d", "rsi_14", "dist_ma20"}


def trailing(values, days, stat="mean"):
    window = pd.DataFrame(values).rolling(days, min_periods=days)
    return getattr(window, stat)().to_numpy(dtype=np.float32)


def forward(values, days, stat="mean"):
    """At i, use exactly i+1 through i+days with no substitutions for gaps."""
    result = np.full(values.shape, np.nan, dtype=np.float32)
    result[:-days] = trailing(values, days, stat)[days:]
    return result


class Panel:
    def __init__(self, frame):
        if frame[["date", "symbol"]].isna().any().any() or frame.duplicated(["date", "symbol"]).any():
            raise ValueError("Null or duplicate market keys")
        self.sessions = pd.DatetimeIndex(frame.date.unique()).sort_values()
        self.symbols = pd.Index(sorted(frame.symbol.unique()))
        self.day = self.sessions.get_indexer(frame.date)
        self.stock = self.symbols.get_indexer(frame.symbol)
        self.shape = (len(self.sessions), len(self.symbols))
        self.raw = frame
        self.present = np.zeros(self.shape, dtype=bool)
        self.present[self.day, self.stock] = True

    def matrix(self, name):
        result = np.full(self.shape, np.nan, dtype=np.float32)
        result[self.day, self.stock] = self.raw[name].to_numpy(dtype=np.float32, na_value=np.nan)
        return result

    def vector(self, matrix):
        return matrix[self.day, self.stock]

    def design(self, names, extras=None):
        fields = {name: self.raw[name].to_numpy(dtype=np.float32, na_value=np.nan) for name in names}
        fields.update(extras or {})
        return pd.DataFrame(fields).replace([np.inf, -np.inf], np.nan)

    def market(self):
        group = self.raw.groupby("date")["nifty50_ret_1d"]
        if group.nunique().gt(1).any():
            raise ValueError("Canonical benchmark varies within session")
        return group.first().reindex(self.sessions).to_numpy(dtype=np.float32)[:, None]

    def liquid(self):
        traded = self.matrix("turnover")
        recent = np.where(self.present, trailing(traded, 60, "median"), np.nan)
        order = np.argsort(-np.nan_to_num(recent, nan=-np.inf), axis=1, kind="stable")[:, :400]
        mask = np.zeros(self.shape, dtype=bool)
        np.put_along_axis(mask, order, True, axis=1)
        return mask & np.isfinite(recent) & (recent > 0)


def load(path=PANEL, fields=FILE):
    columns = ["date", "symbol", *sorted(set(fields))]
    if not set(columns).issubset(pq.ParquetFile(path).schema_arrow.names):
        raise ValueError("Missing required canonical fields")
    return Panel(pd.read_parquet(path, columns=columns))
