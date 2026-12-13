"""Install the verified local 11 December risk receipt without scoring or network access."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.quant_integration.daily_risk_ledger import Accepted, OUTPUT, check, dump, lock_folder, read

DAY = "2026-12-11"
RECEIPT_SHA256 = "0ce5d1c25363d01762c36583fc25a67cd702aa873c92fe6e6f0e896398042220"
STATUS_SHA256 = "8a4017743fa4e5f4c78e1bef7337491a5cfe3a27c48150fd83f74e37d0327dc8"


def install(source, output, accepted):
    status = read(check(source / "forward_status.json", STATUS_SHA256))
    receipt = read(check(source / "receipts" / f"{DAY}.json", RECEIPT_SHA256))
    if accepted.day != DAY or receipt["snapshot_sha256"] != accepted.manifest_hash:
        raise ValueError("The archived risk receipt belongs to a different snapshot")
    with lock_folder(output):
        folder = output / "receipts"
        folder.mkdir(exist_ok=True, mode=0o700)
        if any(p.stem != DAY for p in folder.glob("*.json")):
            raise ValueError("The local ledger has additional dates")
        path = folder / f"{DAY}.json"
        if path.exists():
            check(path, RECEIPT_SHA256)
        else:
            dump(path, receipt, exclusive=True)
        target = output / "forward_status.json"
        if target.exists():
            check(target, STATUS_SHA256)
        else:
            dump(target, status, exclusive=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    install(args.source, args.output, Accepted())
    print(f"Verified {DAY} risk receipt installed at {args.output}")
