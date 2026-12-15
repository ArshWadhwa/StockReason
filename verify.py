#!/usr/bin/env python3
"""StockReason single Python verification entry point."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference.six_engine_registry import APPROVED_ENGINE_IDS, SixEngineRegistry


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run fast manifest, model, and registry checks without full API smoke test.")
    args = parser.parse_args()

    dist_path = ROOT / "config" / "distribution_manifest.json"
    if not dist_path.is_file():
        print("FAIL: Missing config/distribution_manifest.json", file=sys.stderr)
        return 1
    dist = json.loads(dist_path.read_text())

    # 1. Verify all required models & runtime data hashes
    for entry in dist["required_models"] + dist["required_runtime_data"]:
        p = ROOT / entry["path"]
        if not p.is_file():
            print(f"FAIL: Missing required artifact {entry['path']}", file=sys.stderr)
            return 1
        actual = _sha256(p)
        if actual != entry["sha256"]:
            print(f"FAIL: SHA-256 mismatch for {entry['path']}: {actual} != {entry['sha256']}", file=sys.stderr)
            return 1

    # 2. Verify strict six-engine registry and representative inference
    reg = SixEngineRegistry()
    reg.load_all()
    if len(reg.loaded_model_identities) != 6:
        print(f"FAIL: Expected 6 model identities, got {reg.loaded_model_identities}", file=sys.stderr)
        return 1

    union_cols = sorted({c for eid in APPROVED_ENGINE_IDS for c in reg.engine_spec(eid)["features"]})
    sample = pd.DataFrame(np.full((2, len(union_cols)), 0.02, dtype=np.float32), columns=union_cols)
    preds = reg.predict_all(sample)
    assert all(np.isfinite(v).all() for v in preds.values())

    # 3. Verify API & prospective status unless --quick
    if not args.quick:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        res = client.get("/api/v2/engines")
        if res.status_code != 200:
            print(f"FAIL: /api/v2/engines returned {res.status_code}", file=sys.stderr)
            return 1
        body = res.json()
        if len(body.get("domains", [])) != 5 or len(body.get("engines", {})) != 6:
            print("FAIL: /api/v2/engines did not return 5 domains and 6 engines", file=sys.stderr)
            return 1
        print(
            f"OK: Six-engine release {body['release_version']} verified | "
            f"Prospective windows: {body['prospective_windows_matured']}/{body['prospective_windows_required']} ({body['release_status']})"
        )
    else:
        print(f"OK (quick): 6 models + {len(dist['required_runtime_data'])} runtime data artifacts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
