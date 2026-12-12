"""Verified release directories. No pointer means today's layout, version 1."""

from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

REQUIRED = {
    "lightgbm_21d.txt", "catboost_21d.cbm", "excess_classifier_21d.txt",
    "excess_calibration_21d.json", "features_latest.parquet",
}


class ReleaseError(ValueError):
    """Unavailable, incomplete or incoherent release."""


def verified_bundle(directory: Path):
    try:
        manifest = json.loads((directory / "artifact_manifest.json").read_bytes())
        artifacts = manifest["artifacts"]
        if manifest.get("status") == "incomplete" or not REQUIRED <= artifacts.keys():
            raise ReleaseError("Incomplete research artifact set")
        for name, entry in artifacts.items():
            if name != Path(name).name:
                raise ReleaseError("Invalid artifact name")
            actual = sha256((directory / name).read_bytes()).hexdigest()
            if actual != entry["sha256"]:
                raise ReleaseError(f"Hash mismatch for {name}")
        return manifest
    except (OSError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ReleaseError("Unreadable research artifact set") from exc


def active_release(root: Path):
    pointer = root / "ACTIVE_RELEASE"
    version = pointer.read_text().strip() if pointer.is_file() else "v1"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", version):
        raise ReleaseError("Invalid active release identifier")
    directory = root if version == "v1" else root / "releases" / version
    return version, directory, verified_bundle(directory)


def activate(root: Path, version: str):
    """Validate a complete immutable directory before replacing a single pointer."""
    if version == "v1" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", version):
        raise ReleaseError("Versioned release identifier required")
    verified_bundle(root / "releases" / version)
    with NamedTemporaryFile(mode="w", dir=root, delete=False) as stream:
        path = Path(stream.name)
        stream.write(version + "\n")
    path.replace(root / "ACTIVE_RELEASE")


def read_completed_evaluation(path: Path):
    try:
        result = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseError("Unreadable research evaluation") from exc
    if result.get("status") != "complete" or not result.get("overall"):
        raise ReleaseError("Incomplete research evaluation")
    return result
