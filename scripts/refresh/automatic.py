"""Run the verified refresh alongside the local API server."""

import asyncio
import json
import logging
from datetime import datetime, time, timedelta
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from scripts.refresh.hold import active_hold

IST = ZoneInfo("Asia/Kolkata")
CHECK_TIMES = (time(22, 30), time(23, 15))
logger = logging.getLogger("stockreason_api")


def next_check(now):
    day = now.date()
    while True:
        if day.weekday() < 5:
            for clock_time in CHECK_TIMES:
                candidate = datetime.combine(day, clock_time, IST)
                if candidate > now:
                    return candidate
        day += timedelta(days=1)


def snapshot_date(root):
    try:
        pointer = root / "data/refresh/accepted/current.json"
        return json.loads(pointer.read_text())["as_of"]
    except (OSError, ValueError, KeyError):
        return None


async def refresh_once(root):
    logger.info("Checking providers for the latest completed market session")
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-m", "scripts.refresh.refresh_scores", "--refresh",
        cwd=root, stdout=asyncio.subprocess.DEVNULL,
    )
    try:
        code = await process.wait()
    except asyncio.CancelledError:
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except asyncio.TimeoutError:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
        raise
    if code:
        logger.warning("Automatic refresh exited with code %s. See logs/refresh.", code)
    else:
        logger.info("Automatic refresh finished. Saved rankings date is %s.", snapshot_date(root))


async def run_checks(root: Path):
    deadline = None
    while True:
        hold = active_hold(root)
        if hold:
            await asyncio.sleep(min(60, (hold.until - datetime.now(IST)).total_seconds()))
            continue
        if deadline is None or snapshot_date(root) != deadline.date().isoformat():
            try:
                await refresh_once(root)
            except OSError:
                logger.exception("Could not start the automatic refresh")
        deadline = next_check(datetime.now(IST))
        while (seconds := (deadline - datetime.now(IST)).total_seconds()) > 0:
            await asyncio.sleep(min(seconds, 60))
