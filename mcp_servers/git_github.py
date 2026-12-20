"""Scoped Git & GitHub MCP server jailed to WORKSPACES_ROOT/<repo>.

- All git invocations use shell=False argv lists.
- Staging sensitive files (.env*, *.key, *.pem, *.db*, id_rsa*) is blocked.
- GitHub tokens travel exclusively via appkit _meta credentials (never visible to LLM).
- Mutating remote operations require approval (destructive_hint=True).
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from appkit import AUTH_FAILED, credentials_from

MAX_OUTPUT_CHARS = 6000
SENSITIVE_PATTERNS = (
    ".env",
    ".env.*",
    "*.key",
    "*.pem",
    "*.p12",
    "*.db",
    "*.db-*",
    "*.sqlite*",
    "id_rsa*",
    "id_ed25519*",
)
BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,80}$")

mcp = MCPServer("git", log_level="WARNING")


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
    if not target.is_relative_to(root) or target == root:
        raise ToolError("Access denied: repo escapes WORKSPACES_ROOT")
    if not target.exists() or not (target / ".git").exists():
        raise ToolError(f"Git repository not found: {name}")
    return target


def _is_sensitive_name(path_str: str) -> bool:
    bn = Path(path_str).name.lower()
    if bn == ".env.example":
        return False
    return any(fnmatch.fnmatch(bn, pat) for pat in SENSITIVE_PATTERNS)


def _run_git(cwd: Path, args: list[str], timeout: int = 30) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"git command timed out after {timeout}s") from exc
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    if proc.returncode != 0:
        raise ToolError(f"git failed ({proc.returncode}): {out[:1000]}")
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    return out.strip() or "(no output)"


def _github_headers(ctx: Context) -> dict[str, str]:
    creds = credentials_from(ctx)
    token = str(creds.get("token", "")).strip()
    if not token:
        raise ToolError(f"{AUTH_FAILED}: GitHub token missing")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "agent-hub/1.0",
    }


def _github_request(ctx: Context, method: str, path: str, **kwargs) -> dict:
    headers = _github_headers(ctx)
    try:
        with httpx.Client(base_url="https://api.github.com", timeout=30) as client:
            resp = client.request(method, path, headers=headers, **kwargs)
    except httpx.HTTPError as exc:
        raise ToolError(f"Could not reach GitHub ({type(exc).__name__})") from exc
    if resp.status_code == 401:
        raise ToolError(f"{AUTH_FAILED}: GitHub rejected this token")
    if resp.status_code >= 400:
        raise ToolError(f"GitHub HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json() if resp.content else {"ok": True}


@mcp.tool()
def git_status(repo: str) -> str:
    """Show git status --short --branch for a repo inside WORKSPACES_ROOT."""
    return _run_git(_repo_dir(repo), ["status", "--short", "--branch"])


@mcp.tool()
def git_diff(repo: str, staged: bool = False) -> str:
    """Show git diff (capped at 6000 chars)."""
    args = ["diff", "--cached"] if staged else ["diff"]
    return _run_git(_repo_dir(repo), args)


@mcp.tool()
def git_log(repo: str, count: int = 10) -> str:
    """Show recent git commits."""
    n = min(max(1, int(count)), 50)
    return _run_git(_repo_dir(repo), ["log", f"-n{n}", "--oneline"])


@mcp.tool()
def create_branch(repo: str, branch: str) -> str:
    """Create and switch to a new local branch."""
    if not BRANCH_RE.fullmatch(branch) or ".." in branch:
        raise ToolError("Invalid branch name")
    return _run_git(_repo_dir(repo), ["checkout", "-b", branch])


@mcp.tool()
def commit_changes(repo: str, message: str, paths: list[str] | None = None) -> str:
    """Stage specified paths (blocking sensitive files) and create a local commit."""
    cwd = _repo_dir(repo)
    msg = (message or "").strip()
    if not msg:
        raise ToolError("Commit message must not be empty")
    if paths:
        for p in paths:
            if _is_sensitive_name(p):
                raise ToolError(f"Refusing to stage sensitive file: {p}")
            if Path(p).is_absolute() or ".." in Path(p).parts:
                raise ToolError(f"Invalid path: {p}")
        _run_git(cwd, ["add", "--", *paths])
    else:
        status_lines = _run_git(cwd, ["status", "--porcelain"]).splitlines()
        for line in status_lines:
            if line == "(no output)":
                continue
            fname = line[3:].strip().split(" -> ")[-1]
            if _is_sensitive_name(fname):
                raise ToolError(f"Refusing to auto-stage sensitive file: {fname}")
        _run_git(cwd, ["add", "-A"])
    return _run_git(cwd, ["commit", "-m", msg])


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def push_branch(repo: str, branch: str, ctx: Context, remote: str = "origin") -> str:
    """Push a local branch to remote (requires approval)."""
    if not BRANCH_RE.fullmatch(branch) or ".." in branch:
        raise ToolError("Invalid branch name")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", remote):
        raise ToolError("Invalid remote name")
    # Ensure auth token is available via vault when pushing HTTPS remotes
    _ = _github_headers(ctx)
    return _run_git(_repo_dir(repo), ["push", "-u", remote, branch], timeout=60)


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def delete_branch(repo: str, branch: str) -> str:
    """Delete a local branch (requires approval)."""
    if not BRANCH_RE.fullmatch(branch) or ".." in branch or branch in ("main", "master"):
        raise ToolError("Refusing to delete protected or invalid branch")
    return _run_git(_repo_dir(repo), ["branch", "-D", branch])


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def create_pull_request(owner: str, repo: str, title: str, head: str, base: str, body: str, ctx: Context) -> dict:
    """Open a GitHub pull request (requires approval)."""
    return _github_request(
        ctx,
        "POST",
        f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls",
        json={"title": title, "head": head, "base": base, "body": body},
    )


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def merge_pull_request(owner: str, repo: str, pull_number: int, ctx: Context) -> dict:
    """Merge a GitHub pull request (requires approval)."""
    return _github_request(
        ctx,
        "PUT",
        f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{int(pull_number)}/merge",
    )


if __name__ == "__main__":
    mcp.run()
