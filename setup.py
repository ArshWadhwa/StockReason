#!/usr/bin/env python3
"""StockReason cross-platform Python installation orchestrator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "config" / "distribution_manifest.json"
MIN_PYTHON = (3, 10)
MIN_DISK_GB = 2.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _venv_python(venv_dir: Path) -> Path:
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run(cmd: list[str], cwd: Path = ROOT) -> None:
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _atomic_copy_verified(src: Path, dst: Path, expected_sha: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    actual = _sha256(tmp)
    if actual != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {dst}: {actual} != {expected_sha}")
    os.replace(tmp, dst)


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _fetch_artifact(
    entry: dict,
    *,
    repo_id: str,
    repo_type: str,
    revision: str,
    release_version: str,
    local_bundle: Path | None,
    hf_cache: Path,
) -> None:
    rel = entry["path"]
    expected_sha = entry["sha256"]
    dst = ROOT / rel
    if dst.is_file():
        actual = _sha256(dst)
        if actual == expected_sha:
            return
        raise RuntimeError(
            f"Existing artifact corrupted ({rel}): {actual} != {expected_sha}. "
            "Refusing to silently overwrite; remove or inspect the file."
        )

    if local_bundle is not None:
        src = local_bundle / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing artifact in local bundle: {src}")
        _atomic_copy_verified(src, dst, expected_sha)
        return

    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    remote_path = entry.get("remote_path")
    if not remote_path:
        if repo_type == "dataset":
            remote_path = rel.removeprefix("data/")
        else:
            remote_path = f"releases/{release_version}/{Path(rel).name}"
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=remote_path,
            revision=revision,
            cache_dir=str(hf_cache),
        )
    )
    _atomic_copy_verified(downloaded, dst, expected_sha)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-bundle", type=Path, default=None, help="Install verified artifacts from a local bundle directory instead of Hugging Face.")
    parser.add_argument("--skip-frontend", action="store_true", help="Skip npm ci and frontend build.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip post-install verify.py smoke test.")
    args = parser.parse_args()

    print(f"OS: {platform.system()} {platform.release()} | Python: {sys.version.split()[0]}")
    if sys.version_info < MIN_PYTHON:
        raise RuntimeError(f"Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} required.")

    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gb < MIN_DISK_GB:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB free (< {MIN_DISK_GB} GB).")

    node_bin = shutil.which("node")
    npm_bin = shutil.which("npm")
    if not args.skip_frontend and (not node_bin or not npm_bin):
        raise RuntimeError("Node.js and npm are required to build the StockReason frontend.")

    venv_dir = ROOT / ".venv"
    py_exe = _venv_python(venv_dir)
    if not py_exe.is_file():
        print(f"Creating virtual environment at {venv_dir}...")
        venv.create(venv_dir, with_pip=True)

    print("Installing Python dependencies...")
    req_file = ROOT / "requirements.txt"
    _run([str(py_exe), "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    _run([str(py_exe), "-m", "pip", "install", "--quiet", "-r", str(req_file)])

    if Path(sys.executable).resolve() != py_exe.resolve():
        os.execv(str(py_exe), [str(py_exe), str(Path(__file__).resolve()), *sys.argv[1:]])

    if not args.skip_frontend:
        fe_dir = ROOT / "frontend"
        print("Installing frontend dependencies (npm ci) and building...")
        _run([npm_bin, "ci", "--silent"], cwd=fe_dir)
        _run([npm_bin, "run", "build"], cwd=fe_dir)

    for d in ("data/refresh/rc_snapshots", "logs", "models/releases"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)

    env_file = ROOT / ".env"
    env_example = ROOT / ".env.example"
    if not env_file.is_file() and env_example.is_file():
        shutil.copy2(env_example, env_file)
        print("Created .env from .env.example (no credentials embedded).")

    _load_dotenv(env_file)
    manifest = json.loads(MANIFEST_PATH.read_text())
    hf = manifest["huggingface"]
    release_version = manifest["release_version"]
    hf_cache = ROOT / ".cache" / "huggingface"
    for entry in manifest["required_models"]:
        _fetch_artifact(
            entry,
            repo_id=hf["model_repo_id"],
            repo_type="model",
            revision=hf["model_repo_revision"],
            release_version=release_version,
            local_bundle=args.local_bundle,
            hf_cache=hf_cache,
        )
    for entry in manifest["required_runtime_data"]:
        _fetch_artifact(
            entry,
            repo_id=hf["dataset_repo_id"],
            repo_type="dataset",
            revision=hf["dataset_repo_revision"],
            release_version=release_version,
            local_bundle=args.local_bundle,
            hf_cache=hf_cache,
        )

    if not args.skip_verify:
        print("Running verification smoke check...")
        _run([str(py_exe), str(ROOT / "verify.py"), "--quick"])

    print("StockReason setup complete. Next step: python start.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
