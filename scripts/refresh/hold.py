"""Read the time-limited hold shared by refresh jobs and dashboard serving."""

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import NamedTuple


class RefreshHold(NamedTuple):
    as_of: str
    bundle: str
    until: datetime

    def report(self):
        return {
            "status": "paused",
            "rankings_as_of": self.as_of,
            "paused_until": self.until.isoformat(),
            "added_sessions": 0,
        }


def active_hold(root: Path, now: datetime | None = None) -> RefreshHold | None:
    try:
        record = json.loads((root / "config/refresh_hold.json").read_text())
    except FileNotFoundError:
        return None
    until = datetime.fromisoformat(record["until"])
    if until.tzinfo is None:
        raise ValueError("Refresh hold expiry must include a timezone.")
    if (now or datetime.now(UTC)) >= until:
        return None
    return RefreshHold(record["as_of"], record["bundle"], until)
