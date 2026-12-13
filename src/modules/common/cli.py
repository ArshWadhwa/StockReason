import argparse
import json
from pathlib import Path


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def module_cli(evaluate, name):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(f"results/quant_modules/{name}.json"))
    args = parser.parse_args()
    save(args.output, evaluate())
