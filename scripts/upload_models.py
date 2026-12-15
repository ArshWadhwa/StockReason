#!/usr/bin/env python3
"""StockReason — Hugging Face Model Upload Utility.

Stages and uploads both the latest root/experimental model artifacts and legacy checkpoints
to a Hugging Face model repository using an explicit allowlist and official huggingface_hub API.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

try:
    from huggingface_hub import HfApi, create_repo, get_token
    HAS_HF = True
except ImportError:
    HAS_HF = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("upload_models")

DEFAULT_REPO_ID = "stockreason-models"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

LATEST_FILES = [
    "artifact_manifest.json",
    "manifest.json",
    "config.json",
    "lightgbm_21d.txt",
    "catboost_21d.cbm",
    "excess_classifier_21d.txt",
    "excess_calibration_21d.json",
    "features_latest.parquet",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()


def prepare_staging_bundle(staging_dir: Path, models_dir: Path = MODELS_DIR) -> Path:
    """Stage latest, experimental, and legacy model artifacts with a SHA-256 checksum index."""
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    checksums: dict[str, str] = {}

    def copy_tracked(src: Path, rel_dst: str) -> None:
        if not src.is_file():
            return
        dst = staging_dir / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        checksums[rel_dst] = sha256_file(src)

    # 1. Latest root models & manifests
    for fname in LATEST_FILES:
        copy_tracked(models_dir / fname, fname)

    # 2. Experimental models
    exp_dir = models_dir / "experimental"
    if exp_dir.is_dir():
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                copy_tracked(p, f"experimental/{p.relative_to(exp_dir).as_posix()}")

    # 3. Legacy models (preserve backward-compatible paths)
    legacy_dir = models_dir / "legacy"
    if legacy_dir.is_dir():
        for fname in ["manifest.json", "config.json", "lightgbm_21d.txt", "catboost_21d.cbm"]:
            copy_tracked(legacy_dir / fname, f"legacy/{fname}")
        copy_tracked(legacy_dir / "lightgbm_21d.txt", "lightgbm/model.txt")
        copy_tracked(legacy_dir / "catboost_21d.cbm", "catboost/model.cbm")

    with open(staging_dir / "checksums.json", "w") as f:
        json.dump(checksums, f, indent=2, sort_keys=True)

    with open(staging_dir / "README.md", "w") as f:
        f.write("""---
language: en
tags:
- finance
- equity-forecasting
- lightgbm
- catboost
- indian-markets
license: mit
---

# StockReason Model Distribution & Research Checkpoints

Hosts verified latest, experimental, and legacy model artifacts for **StockReason**.
""")

    return staging_dir


def resolve_repo_id(api: "HfApi", repo_id: str) -> str:
    if "/" in repo_id:
        return repo_id
    owner = api.whoami().get("name")
    return f"{owner}/{repo_id}" if owner else repo_id


def main() -> None:
    token = os.environ.get("HF_TOKEN") or (get_token() if HAS_HF else None)
    repo_id = os.environ.get("HF_REPO_ID", DEFAULT_REPO_ID)
    staging_dir = MODELS_DIR / "hf_staging"

    logger.info("Preparing Hugging Face staging bundle at %s...", staging_dir)
    prepare_staging_bundle(staging_dir)
    logger.info("Staging bundle prepared successfully.")

    if not HAS_HF:
        logger.error("huggingface_hub is not installed in current environment.")
        sys.exit(1)

    if not token:
        logger.warning(
            "HF_TOKEN is not set. Local bundle is staged at '%s', "
            "but remote upload is BLOCKED pending Hugging Face authentication.",
            staging_dir,
        )
        print("HF_UPLOAD_STATUS: BLOCKED_NO_TOKEN")
        sys.exit(0)

    try:
        api = HfApi(token=token)
        full_repo_id = resolve_repo_id(api, repo_id)
        create_repo(full_repo_id, token=token, private=True, exist_ok=True, repo_type="model")
        logger.info("Uploading model bundle to %s (private)...", full_repo_id)
        api.upload_folder(
            folder_path=str(staging_dir),
            repo_id=full_repo_id,
            repo_type="model",
            commit_message="chore: release StockReason latest & legacy model artifacts",
        )
        logger.info("Uploaded model bundle to https://huggingface.co/%s", full_repo_id)
        print("HF_UPLOAD_STATUS: SUCCESS")
    except Exception as e:
        logger.exception("Failed to upload to Hugging Face: %s", str(e))
        print(f"HF_UPLOAD_STATUS: FAILED ({e})")
        sys.exit(1)


if __name__ == "__main__":
    main()
