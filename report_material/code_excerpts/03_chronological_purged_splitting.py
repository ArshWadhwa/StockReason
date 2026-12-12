# Archived excerpt. For active implementations, see docs/ACTIVE_CODE_MAP.md.
"""
Code Excerpt: Chronological Data Splitting with Label Realization Purging
Source: src/preprocessing/splitting.py
"""

from typing import Dict, Any
import pandas as pd

def create_purged_horizon_partitions(
    df: pd.DataFrame,
    horizon: int = 21,
    train_end_date: str = "2022-12-31",
    calib_start_date: str = "2023-01-01",
    calib_end_date: str = "2023-12-31",
    eval_start_date: str = "2024-01-01",
) -> Dict[str, Any]:
    """
    Splits canonical panel chronologically and applies boundary-crossing
    label-end realization purging (t + H) to guarantee zero lookahead bias.
    """
    dates = pd.to_datetime(df["date"])
    train_end = pd.to_datetime(train_end_date)
    calib_end = pd.to_datetime(calib_end_date)

    # 1. Base chronological masks
    train_mask = dates <= train_end
    calib_mask = (dates >= pd.to_datetime(calib_start_date)) & (dates <= calib_end)
    eval_mask = dates >= pd.to_datetime(eval_start_date)

    # 2. Label-end purging: purge rows whose 21-day target realizes across boundary
    if f"target_realization_date_{horizon}d" in df.columns:
        realization_dates = pd.to_datetime(df[f"target_realization_date_{horizon}d"])
        # Purge train rows realizing in or after calibration period
        train_purge = realization_dates >= pd.to_datetime(calib_start_date)
        train_mask = train_mask & (~train_purge)
        # Purge calib rows realizing in or after eval period
        calib_purge = realization_dates >= pd.to_datetime(eval_start_date)
        calib_mask = calib_mask & (~calib_purge)

    return {
        "train_indices": df.index[train_mask],
        "calib_indices": df.index[calib_mask],
        "eval_indices": df.index[eval_mask],
        "metrics": {
            "train_rows": int(train_mask.sum()),
            "calib_rows": int(calib_mask.sum()),
            "eval_rows": int(eval_mask.sum()),
        }
    }
