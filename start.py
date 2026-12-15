#!/usr/bin/env python3
"""StockReason cross-platform Python application launcher."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _venv_python() -> Path:
    if platform.system() == "Windows":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python"


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _wait_http(url: str, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=4173)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    py_exe = _venv_python()
    if not py_exe.is_file():
        py_exe = Path(sys.executable)

    if not args.skip_verify:
        subprocess.run([str(py_exe), str(ROOT / "verify.py"), "--quick"], cwd=str(ROOT), check=True)

    if _port_in_use("127.0.0.1", args.api_port):
        raise RuntimeError(f"API port {args.api_port} is already in use.")
    if _port_in_use("127.0.0.1", args.ui_port):
        raise RuntimeError(f"Frontend port {args.ui_port} is already in use.")

    npm_bin = shutil.which("npm")
    if not npm_bin:
        raise RuntimeError("npm executable not found on PATH.")

    children: list[subprocess.Popen] = []
    stopping = False

    def _shutdown(*_args):
        nonlocal stopping
        stopping = True
        for proc in reversed(children):
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    proc.terminate()
        for proc in reversed(children):
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        api_proc = subprocess.Popen(
            [str(py_exe), "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(args.api_port)],
            cwd=str(ROOT),
            start_new_session=True,
        )
        children.append(api_proc)
        if not _wait_http(f"http://127.0.0.1:{args.api_port}/api/v2/engines", timeout=25.0):
            raise RuntimeError("Backend API failed health check within 25s.")

        fe_proc = subprocess.Popen(
            [npm_bin, "run", "preview", "--", "--host", "127.0.0.1", "--port", str(args.ui_port)],
            cwd=str(ROOT / "frontend"),
            start_new_session=True,
        )
        children.append(fe_proc)
        if not _wait_http(f"http://127.0.0.1:{args.ui_port}/", timeout=15.0):
            raise RuntimeError("Frontend preview server failed to respond within 15s.")

        print(f"StockReason running: UI=http://127.0.0.1:{args.ui_port} | API=http://127.0.0.1:{args.api_port}")
        print("Press Ctrl+C to stop.")
        while not stopping and all(p.poll() is None for p in children):
            time.sleep(0.5)
    finally:
        _shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
