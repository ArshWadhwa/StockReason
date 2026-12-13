"""Fixed chronological partitions with a full trading-session embargo."""
import numpy as np
import pandas as pd


def split_masks(sessions, horizon):
    sessions = pd.DatetimeIndex(sessions)
    if horizon < 1 or not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Expected an increasing unique exchange calendar and positive horizon")
    position = np.arange(len(sessions))
    calibration = sessions.searchsorted("2023-01-01")
    test = sessions.searchsorted("2024-01-01")
    return {
        "train": position + horizon < calibration,
        "calibration": (position >= calibration) & (position + horizon < test),
        "test": (position >= test) & (position + horizon < len(sessions)),
    }
