"""Resolve targets using observations from the local exchange data."""

from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
import re

import pandas as pd
from src.utils.config import PROJECT_ROOT


def parse_observation_date(value=None) -> date:
    if value is None:
        return datetime.now(ZoneInfo("Asia/Kolkata")).date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Expected an ISO date in YYYY-MM-DD form")
    return date.fromisoformat(value)


@lru_cache(maxsize=4)
def _observed(files):
    canonical, *tapes = files
    sessions = pd.DatetimeIndex([])
    for name, present in tapes:
        if present:
            frame = pd.read_parquet(name)
            index = frame.index if isinstance(frame.index, pd.DatetimeIndex) else frame["date"]
            sessions = sessions.union(pd.DatetimeIndex(index).tz_localize(None).normalize())
    if canonical[1]:
        frame = pd.read_parquet(canonical[0], columns=["date"])
        panel = pd.DatetimeIndex(frame.date.unique()).normalize()
        # Use the index tape over its observed span. Outside that span use panel sessions.
        if len(sessions):
            panel = panel[(panel < sessions.min()) | (panel > sessions.max())]
        sessions = sessions.union(panel)
    return sessions.unique().sort_values()


def observed_sessions():
    paths = [
        PROJECT_ROOT / "data/processed/canonical_panel.parquet",
        PROJECT_ROOT / "data/raw/indices/nifty_50.parquet",
        PROJECT_ROOT / "data/external/sector_indices/NIFTY_50.parquet",
    ]
    return _observed(tuple((str(path), path.stat().st_mtime_ns if path.is_file() else None) for path in paths))


def is_trading_day(day: date) -> bool:
    return pd.Timestamp(parse_observation_date(day)) in observed_sessions()


def get_target_trading_date(start_date=None, horizon_days: int = 21) -> str | None:
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or not 1 <= horizon_days <= 126:
        raise ValueError("Horizon must be between 1 and 126 sessions")
    start = pd.Timestamp(parse_observation_date(start_date))
    sessions = observed_sessions()
    index = sessions.searchsorted(start, side="right") + horizon_days - 1
    if index >= len(sessions) or start < sessions[0]:
        return None
    return sessions[index].date().isoformat()


def compute_trading_calendar_sessions(df: pd.DataFrame, date_col: str = "date") -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(df[date_col].unique()))
