"""Sandboxed execution of LLM-generated code.

Docker mode runs the script in a throw-away container with:
  * no network, read-only root filesystem, no extra privileges
  * memory / CPU / process limits and a hard timeout
  * only the run folder mounted at /work

Local mode (SANDBOX_MODE=local) is provided for development only and is NOT isolated.
"""

import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from config import settings

PROJECT_ROOT = Path(__file__).resolve().parent
MAX_CHARS = 4000


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


def _tail(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return "...[truncated]...\n" + text[-MAX_CHARS:]


def image_exists() -> bool:
    try:
        p = subprocess.run(
            ["docker", "image", "inspect", settings.sandbox_image],
            capture_output=True,
        )
        return p.returncode == 0
    except FileNotFoundError:
        return False


def build_image():
    """Build the sandbox image from Dockerfile.sandbox. Returns (ok, message)."""
    try:
        p = subprocess.run(
            [
                "docker", "build",
                "-f", str(PROJECT_ROOT / "Dockerfile.sandbox"),
                "-t", settings.sandbox_image,
                str(PROJECT_ROOT),
            ],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return False, "Docker is not installed or not in PATH."
    return p.returncode == 0, _tail((p.stdout or "") + (p.stderr or ""))


def _run_docker(workdir: Path, script: str) -> ExecResult:
    if not image_exists():
        ok, msg = build_image()
        if not ok:
            return ExecResult(False, "", f"Sandbox image is unavailable: {msg}", -1)

    name = f"ads-{uuid.uuid4().hex[:12]}"
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--memory", settings.sandbox_memory,
        "--cpus", str(settings.sandbox_cpus),
        "--pids-limit", "256",
        "--security-opt", "no-new-privileges",
        "--cap-drop", "ALL",
        "--read-only",
        "--tmpfs", "/tmp:rw,size=512m",
        "-e", "HOME=/tmp",
        "-e", "MPLCONFIGDIR=/tmp/mpl",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{workdir.resolve()}:/work",
        "-w", "/work",
    ]
    if os.name == "posix":  # files written in /work belong to the host user
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += [settings.sandbox_image, "python", script]

    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=settings.sandbox_timeout
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return ExecResult(
            False, "", f"Timeout: script exceeded {settings.sandbox_timeout}s.", -1, True
        )
    except FileNotFoundError:
        return ExecResult(False, "", "Docker is not installed or not in PATH.", -1)

    return ExecResult(p.returncode == 0, _tail(p.stdout), _tail(p.stderr), p.returncode)


def _run_local(workdir: Path, script: str) -> ExecResult:
    try:
        p = subprocess.run(
            [sys.executable, script],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=settings.sandbox_timeout,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )
    except subprocess.TimeoutExpired:
        return ExecResult(
            False, "", f"Timeout: script exceeded {settings.sandbox_timeout}s.", -1, True
        )
    return ExecResult(p.returncode == 0, _tail(p.stdout), _tail(p.stderr), p.returncode)


def run_script(workdir: Path, script: str = "script.py") -> ExecResult:
    workdir = Path(workdir)
    if settings.sandbox_mode == "local":
        return _run_local(workdir, script)
    return _run_docker(workdir, script)
