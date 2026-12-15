"""Capture and settle risk forecasts from accepted local data. This entry point never fits models."""
import argparse
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
IST = ZoneInfo("Asia/Kolkata")
OUTPUT = ROOT / "data/refresh/risk_ledger"
LOCK = ROOT / "docs/quant_modules/risk_promotion_lock.json"
HORIZONS = {
    "delivery_churn": 21, "liquidity_regime": 21, "pairwise_risk_ranking": 21,
    "raw_downside_floor": 21, "liquidity_challenger": 21, "volatility_huber_range": 21,
    "volatility_yz": 21, "gap_1d": 1, "gap_21d": 21, "beta_60d": 60, "beta_126d": 126,
}
PRODUCTION = tuple(HORIZONS)[:4]
CAPTURE_TIME = time(15, 30)
REVIEW_WINDOWS = 6


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    def reject(token):
        raise ValueError(f"Non-finite JSON constant {token}")
    return json.loads(path.read_bytes(), parse_constant=reject)


def check(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return path


def under(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Tracked file escaped its source directory")
    return path


def dump(path, value, *, exclusive=False):
    data = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if not exclusive and path.is_file() and path.read_bytes() == data:
        return sha256(data).hexdigest()
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            if exclusive:
                os.link(tmp, path)
            else:
                tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return sha256(data).hexdigest()


@contextmanager
def lock_folder(folder):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (folder / ".lock").open("a") as stream:
        if fcntl is not None:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield
        else:
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Expected an explicit offset")
    return result


def realized_at(day, horizon):
    return datetime.combine(date.fromisoformat(day), time(9, 15) if horizon == 1 else CAPTURE_TIME, IST)


def validate_times(cutoff, created, target=None):
    if created < cutoff or (target is not None and created >= target):
        raise ValueError("Forecast violates its information / outcome time boundary")


class Accepted:
    def __init__(self, root=ROOT):
        self.root = root
        self.pointer = read(root / "data/refresh/accepted/current.json")
        self.day = date.fromisoformat(self.pointer["as_of"]).isoformat()
        self.cutoff = timestamp(self.pointer["last_successful_refresh"])
        self.sessions = self.pointer["calendar_sessions"]
        if self.sessions != sorted(set(self.sessions)) or not self.sessions or self.sessions[-1] != self.day:
            raise ValueError("Accepted session list is invalid")
        self.manifest_path = under(root, self.pointer["bundle"] + "/manifest.json")
        self.manifest_hash = digest(self.manifest_path)
        manifest = read(self.manifest_path)
        if manifest["as_of"] != self.day:
            raise ValueError("Accepted manifest and pointer disagree")
        self.files = manifest["sources"]
        self.features = self.verified("features")
        feature_hash = self.files[self.pointer["features"]]["sha256"]
        proof = next((name for name in self.pointer["supporting_sources"]
                      if name.endswith("/sources/provenance.json")), None)
        self.vendor = check(under(root, proof), self.files[proof]["sha256"]) if proof else None
        self.source = {
            "feature_file": self.pointer["features"], "feature_sha256": feature_hash,
            "snapshot": self.pointer["bundle"] + "/manifest.json", "snapshot_sha256": self.manifest_hash,
        }

    def verified(self, field):
        name = self.pointer[field]
        return check(under(self.root, name), self.files[name]["sha256"])


def module_record(name, rows, source, cutoff, created, dates, *, threshold=None, model_hashes=None):
    horizon = HORIZONS[name]
    symbols = [row["symbol"] for row in rows]
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError(f"Invalid symbol keys for {name}")
    if not all(math.isfinite(row["prediction"]) and all(math.isfinite(x) for x in row["baselines"].values())
               for row in rows):
        raise ValueError(f"Non-finite forecast for {name}")
    start = dates[0]
    later = dates[1:]
    target = realized_at(later[horizon-1], horizon) if len(later) >= horizon else None
    validate_times(cutoff, created, target)
    earliest_possible = realized_at((date.fromisoformat(start) + timedelta(days=horizon)).isoformat(), horizon)
    return {
        "horizon_sessions": horizon, "information_cutoff": cutoff.isoformat(),
        "forecast_created_at": created.astimezone(UTC).isoformat(),
        "forecast_created_at_ist": created.astimezone(IST).isoformat(),
        "target_realization_at": target.isoformat() if target else None,
        "causality": ("verified" if target or created < earliest_possible else "awaiting_exact_target_session"),
        "source": source, "model_sha256": model_hashes or {}, "threshold": threshold, "rows": rows,
    }


def aligned_rows(rows, actual):
    comparable = [(r, actual.get(r["symbol"])) for r in rows]
    return [(r, y) for r, y in comparable if y is not None and math.isfinite(y)]


def metrics(name, rows, actual, threshold):
    paired = aligned_rows(rows, actual)
    if not paired:
        return {"matched_rows": 0, "missing_outcomes": len(rows), "metrics": {}}
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from scipy.stats import kendalltau

    y = np.array([actual for _, actual in paired])
    columns = {"model": [(row["prediction"], i) for i, (row, _) in enumerate(paired)]}
    for i, (row, _) in enumerate(paired):
        for key, value in row["baselines"].items():
            columns.setdefault(key, []).append((value, i))
    def summarize(p, index):
        truth = y[list(index)]
        result = {"matched_rows": len(truth)}
        if name == "raw_downside_floor":
            delta = truth - p
            result.update(pinball=float(np.maximum(.1 * delta, -.9 * delta).mean()),
                          coverage=float((delta >= 0).mean()))
        elif name in {"pairwise_risk_ranking", "volatility_huber_range", "volatility_yz"}:
            tau = kendalltau(truth, p).statistic if len(truth) > 1 else np.nan
            result.update(mae=float(abs(truth-p).mean()), kendall_tau=float(tau) if np.isfinite(tau) else None)
            if len(truth) > 1:
                rng = np.random.default_rng(42)
                left = rng.integers(len(truth), size=1000)
                right = (left+rng.integers(1, len(truth), size=1000)) % len(truth)
                order = np.sign(truth[left] - truth[right])
                estimate = np.sign(p[left] - p[right])
                good = order != 0
                hits = np.where(estimate == 0, .5, estimate == order)
                result["pair_accuracy"] = float(hits[good].mean()) if good.any() else None
                trail = np.array([paired[i][0]["baselines"].get("vol60", np.nan) for i in index])
                a, b = trail[left], trail[right]
                hard = good & (abs(a-b) <= .20*(a+b)/2)
                result["hard_pair_accuracy"] = float(hits[hard].mean()) if hard.any() else None
        else:
            event = truth <= threshold if name == "gap_1d" else truth >= threshold
            mixed = len(set(event)) > 1
            result.update(brier=float(((p-event)**2).mean()), accuracy=float(((p>=.5)==event).mean()),
                          average_precision=float(average_precision_score(event, p)) if mixed else None,
                          roc_auc=float(roc_auc_score(event, p)) if mixed else None)
        return result

    out = {}
    for key, values in columns.items():
        p, index = zip(*values, strict=True)
        result = summarize(np.array(p), index)
        if key != "model":
            model = np.array([paired[i][0]["prediction"] for i in index])
            result["model_on_same_rows"] = summarize(model, index)
            result["missing_baseline_rows"] = len(paired)-len(index)
        out[key] = result
    return {"matched_rows": len(paired), "missing_outcomes": len(rows)-len(paired), "metrics": out}


def settle(receipts, sessions, outcome):
    reports = []
    windows = {key: [] for key in HORIZONS}
    earliest = {}
    for receipt, checksum in receipts:
        day = receipt["snapshot_date"]
        position = sessions.index(day) if day in sessions else None
        modules = {}
        for key, module in receipt["modules"].items():
            horizon = HORIZONS[key]
            total = len(module["rows"])
            elapsed = min(horizon, len(sessions)-position-1) if position is not None else 0
            result = {"status": "pending", "scored_rows": total, "target_realization_at": None,
                      "sessions_matured": elapsed, "horizon_sessions": horizon, "matched_rows": None,
                      "missing_outcomes": None}
            if position is not None and elapsed == horizon:
                end = sessions[position+horizon]
                target = realized_at(end, horizon)
                result["target_realization_at"] = target.isoformat()
                try:
                    validate_times(timestamp(module["information_cutoff"]),
                                   timestamp(module["forecast_created_at"]), target)
                except ValueError:
                    result["status"] = "captured_too_late"
                else:
                    actual = outcome(key, day, end)
                    result.update(status="matured", **metrics(key, module["rows"], actual, module["threshold"]))
                    if not result["matched_rows"]:
                        result["status"] = "no_verified_outcomes"
                    elif not windows[key] or day >= windows[key][-1]["end"]:
                        windows[key].append({"start": day, "end": end})
            modules[key] = result
            capture = module["forecast_created_at_ist"]
            if key not in earliest or timestamp(capture) < timestamp(earliest[key]):
                earliest[key] = capture
        reports.append({"snapshot_date": day, "receipt_sha256": checksum, "modules": modules,
                        "unavailable": receipt["unavailable"]})
    return {"receipts": reports, "minimum_windows_for_review": REVIEW_WINDOWS,
            "modules": {key: {"non_overlapping_matured_windows": len(windows[key]),
                              "first_receipt_at_ist": earliest.get(key),
                              "windows": windows[key]} for key in HORIZONS}}


def daily(snapshot, output, make, outcome):
    with lock_folder(output):
        folder = output / "receipts"
        folder.mkdir(exist_ok=True, mode=0o700)
        dest = folder / f"{snapshot.day}.json"
        created_receipt = not dest.exists()
        if created_receipt:
            receipt = make()
            dump(dest, receipt, exclusive=True)
        records = []
        for path in sorted(folder.glob("20*.json")):
            payload = read(path)
            if payload["snapshot_date"] != path.stem:
                raise ValueError("Receipt filename does not match its date")
            records.append((payload, digest(path)))
        status = settle(records, snapshot.sessions, outcome)
        status["available_through"] = snapshot.day
        status["snapshot_sha256"] = snapshot.manifest_hash
        status["receipt_count"] = len(records)
        status["current_receipt_sha256"] = digest(dest)
        dump(output / "forward_status.json", status)
    return created_receipt, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("STOCKREASON_RISK_LEDGER", OUTPUT)))
    parser.add_argument("--private-inputs", type=Path, required=True,
                        help="Local directory prepared with the original research files")
    args = parser.parse_args()
    os.umask(0o077)
    from scripts.quant_integration.risk_ledger_inputs import Inputs
    accepted = Accepted()
    inputs = Inputs(accepted, args.private_inputs)
    written, status = daily(accepted, args.output, inputs.capture, inputs.outcome)
    print(json.dumps({"created": written, "forward_status": status}, allow_nan=False))


if __name__ == "__main__":
    main()
