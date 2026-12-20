"""Allowlisted build/test runner MCP server with ARM64 CPU/timeout/output caps.

- Runs shell=False inside WORKSPACES_ROOT/<repo>.
- Prefixes with `nice -n 10` on POSIX, sets MAKEFLAGS=-j1 and OMP_NUM_THREADS=1.
- Keeps the TAIL 6000 chars so test failure summaries aren't lost.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

MAX_OUTPUT_CHARS = 6000
DEFAULT_TIMEOUT_SEC = 120
DEFAULT_ALLOWED = (
    "pytest",
    "python -m unittest",
    "python -m py_compile",
    "python3 -m unittest",
    "python3 -m py_compile",
    "ruff",
    "npm test",
    "npm run build",
    "npm run lint",
    "npx tsc --noEmit",
)

mcp = MCPServer("build", log_level="WARNING")


def _root() -> Path:
    raw = os.environ.get("WORKSPACES_ROOT", "").strip()
    if not raw:
        raw = str(Path(__file__).resolve().parent.parent / "workspaces")
    root = Path(raw).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _repo_dir(repo: str) -> Path:
    root = _root()
    name = (repo or "").strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ToolError("repo must be a single directory name inside WORKSPACES_ROOT")
    target = (root / name).resolve(strict=False)
    if not target.is_relative_to(root) or not target.exists():
        raise ToolError(f"Workspace repo not found: {name}")
    return target


def _allowed_prefixes() -> tuple[tuple[str, ...], ...]:
    raw = os.environ.get("BUILD_ALLOWED_CMDS", "").strip()
    items = [p.strip() for p in raw.split(",") if p.strip()] if raw else list(DEFAULT_ALLOWED)
    return tuple(tuple(shlex.split(p)) for p in items if p.strip())


def _is_allowlisted(argv: list[str]) -> bool:
    for prefix in _allowed_prefixes():
        if len(argv) >= len(prefix) and tuple(argv[: len(prefix)]) == prefix:
            return True
    return False


def _tail_cap(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return "...[truncated head]\n" + text[-MAX_OUTPUT_CHARS:]


def _resolve_executable(argv: list[str]) -> list[str]:
    if not argv:
        return argv
    cmd = argv[0]
    if cmd == "python":
        return [sys.executable, *argv[1:]]
    if cmd == "python3" and shutil.which("python3") is None:
        return [sys.executable, *argv[1:]]
    venv_bin = Path(sys.executable).parent / cmd
    if shutil.which(cmd) is None and venv_bin.exists():
        return [str(venv_bin), *argv[1:]]
    return argv


def _execute(cwd: Path, argv: list[str], timeout_sec: int) -> dict:
    timeout = min(max(5, int(timeout_sec)), 300)
    resolved_argv = _resolve_executable(argv)
    env = {
        **os.environ,
        "MAKEFLAGS": "-j1",
        "OMP_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    }
    full_argv = resolved_argv
    if os.name == "posix" and shutil.which("nice"):
        full_argv = ["nice", "-n", "10", *resolved_argv]
    try:
        proc = subprocess.run(
            full_argv,
            cwd=str(cwd),
            shell=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "exit_code": None,
            "timed_out": True,
            "output": _tail_cap(f"Timed out after {timeout}s\n{exc.stdout or ''}\n{exc.stderr or ''}"),
        }
    except FileNotFoundError:
        raise ToolError(f"Command binary not found: {argv[0]}")
    combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "timed_out": False,
        "output": _tail_cap(combined.strip() or "(no output)"),
    }


@mcp.tool()
def run_allowlisted(repo: str, command: str, timeout_sec: int = DEFAULT_TIMEOUT_SEC) -> dict:
    """Run an allowlisted build/test/lint command inside WORKSPACES_ROOT/<repo> (nice -n 10)."""
    argv = shlex.split(command or "")
    if not argv:
        raise ToolError("command must not be empty")
    if not _is_allowlisted(argv):
        raise ToolError(
            "Command not in BUILD_ALLOWED_CMDS allowlist. "
            "Use pytest, python -m unittest, python -m py_compile, ruff, npm test/build/lint, or npx tsc --noEmit."
        )
    return _execute(_repo_dir(repo), argv, timeout_sec)


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def run_custom_command(repo: str, command: str, timeout_sec: int = DEFAULT_TIMEOUT_SEC) -> dict:
    """Run a non-allowlisted command inside WORKSPACES_ROOT/<repo> (requires approval)."""
    argv = shlex.split(command or "")
    if not argv:
        raise ToolError("command must not be empty")
    return _execute(_repo_dir(repo), argv, timeout_sec)


if __name__ == "__main__":
    mcp.run()
