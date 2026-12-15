#!/usr/bin/env python3
"""StockReason single Python daily refresh entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.refresh.refresh_scores import refresh_pipeline, run as check_upstream_run
from scripts.refresh.sources import PublicSources


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-upstream", action="store_true", help="Check whether a newer trading session is available.")
    mode.add_argument("--run", action="store_true", help="Execute full verified refresh and staging pipeline.")
    args = parser.parse_args()

    source = PublicSources()
    if args.check_upstream:
        report = check_upstream_run(ROOT, source, download=False)
    else:
        report = refresh_pipeline(ROOT, source)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("status") not in {"blocked", "validation_blocked"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
