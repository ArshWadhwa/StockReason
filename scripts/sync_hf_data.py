#!/usr/bin/env python3
"""StockReason — Hugging Face Dataset Sync & First-Instance Bootstrap.

Uploads local dataset artifacts from data/ to a Hugging Face dataset repository
and retrieves them automatically when running on a fresh instance where data/ is missing.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

try:
    from huggingface_hub import HfApi, create_repo, get_token, snapshot_download
    HAS_HF = True
except ImportError:
    HAS_HF = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("sync_hf_data")

DEFAULT_DATASET_REPO_ID = "stockreason-data"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
ALLOW_PATTERNS = [
    "DATA_CONTRACTS.md",
    "_flat.csv",
    "_wide.csv",
    "_qoq_delta.csv",
    "_signals.csv",
    "processed/**",
    "derived/**",
    "raw/**",
    "external/**",
    "refresh/**",
]


def is_dataset_present(data_dir: Path) -> bool:
    """Return True if core dataset directories already exist with files."""
    return (
        (data_dir / "processed").is_dir()
        and any((data_dir / "processed").iterdir())
        and (data_dir / "refresh").is_dir()
        and any((data_dir / "refresh").iterdir())
    )


def resolve_repo_id(api: "HfApi", repo_id: str) -> str:
    if "/" in repo_id:
        return repo_id
    owner = api.whoami().get("name")
    return f"{owner}/{repo_id}" if owner else repo_id


def ensure_datasets_ready(
    data_dir: Path = DEFAULT_DATA_DIR,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Retrieve dataset bundle from Hugging Face on first instance if data/ is missing."""
    if is_dataset_present(data_dir):
        return True

    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("STOCKREASON_HF_BOOTSTRAP", "1") == "0":
        logger.info("Dataset bootstrap skipped (offline mode or STOCKREASON_HF_BOOTSTRAP=0).")
        return False

    if not HAS_HF:
        logger.warning("huggingface_hub is not installed; cannot retrieve dataset from Hugging Face.")
        return False

    repo_id = repo_id or os.environ.get("HF_DATASET_REPO_ID", DEFAULT_DATASET_REPO_ID)
    token = token or os.environ.get("HF_TOKEN") or get_token()

    if "/" not in repo_id and not token:
        logger.warning(
            "Dataset directory missing and HF_DATASET_REPO_ID='%s' has no owner namespace without HF_TOKEN.",
            repo_id,
        )
        return False

    try:
        full_repo_id = resolve_repo_id(HfApi(token=token), repo_id) if token else repo_id
        data_dir.mkdir(parents=True, exist_ok=True)
        logger.info("First instance detected: retrieving dataset from Hugging Face (%s)...", full_repo_id)
        snapshot_download(
            repo_id=full_repo_id,
            repo_type="dataset",
            local_dir=str(data_dir),
            token=token,
        )
        logger.info("Dataset retrieved successfully into %s.", data_dir)
        return is_dataset_present(data_dir)
    except Exception as exc:
        logger.warning("Failed to retrieve dataset from Hugging Face (%s): %s", repo_id, exc)
        return False


def upload_datasets(
    data_dir: Path = DEFAULT_DATA_DIR,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    include_indian_markets: bool = False,
) -> int:
    if not HAS_HF:
        logger.error("huggingface_hub is not installed.")
        return 1

    token = token or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        logger.warning("HF_TOKEN is not set. Remote dataset upload is BLOCKED pending authentication.")
        print("HF_DATASET_UPLOAD_STATUS: BLOCKED_NO_TOKEN")
        return 0

    if not data_dir.is_dir():
        logger.error("Data directory '%s' does not exist.", data_dir)
        return 1

    api = HfApi(token=token)
    full_repo_id = resolve_repo_id(api, repo_id or os.environ.get("HF_DATASET_REPO_ID", DEFAULT_DATASET_REPO_ID))
    create_repo(full_repo_id, token=token, private=True, exist_ok=True, repo_type="dataset")

    patterns = None if include_indian_markets else ALLOW_PATTERNS
    logger.info("Uploading dataset files from %s to %s (private)...", data_dir, full_repo_id)
    api.upload_folder(
        folder_path=str(data_dir),
        repo_id=full_repo_id,
        repo_type="dataset",
        allow_patterns=patterns,
        commit_message="chore: sync StockReason dataset artifacts",
    )
    logger.info("Uploaded dataset bundle to https://huggingface.co/datasets/%s", full_repo_id)
    print("HF_DATASET_UPLOAD_STATUS: SUCCESS")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync StockReason dataset files with Hugging Face.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--upload", action="store_true", help="Upload local data/ bundle to Hugging Face.")
    group.add_argument("--download", action="store_true", help="Retrieve data/ bundle from Hugging Face if missing.")
    parser.add_argument("--include-indian-markets", action="store_true", help="Also upload 1.2GB data/indian-markets/.")
    parser.add_argument("--repo-id", default=None, help="Target Hugging Face dataset repo id.")
    args = parser.parse_args()

    if args.upload:
        sys.exit(upload_datasets(repo_id=args.repo_id, include_indian_markets=args.include_indian_markets))
    ok = ensure_datasets_ready(repo_id=args.repo_id)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
