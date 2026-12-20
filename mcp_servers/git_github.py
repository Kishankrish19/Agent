"""Scoped Git & GitHub MCP server jailed to WORKSPACES_ROOT/<repo>.

- All git invocations use shell=False argv lists.
- Staging sensitive files (.env*, *.key, *.pem, *.db*, id_rsa*) is blocked.
- GitHub tokens travel exclusively via appkit _meta credentials (never visible to LLM).
- Mutating remote operations require approval (destructive_hint=True).
"""
from __future__ import annotations

import base64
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


def _repo_dir(repo: str, *, require_git: bool = True, create: bool = False) -> Path:
    root = _root()
    name = (repo or "").strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ToolError("repo must be a single directory name inside WORKSPACES_ROOT")
    target = (root / name).resolve(strict=False)
    if not target.is_relative_to(root) or target == root:
        raise ToolError("Access denied: repo escapes WORKSPACES_ROOT")
    if not target.exists():
        if create:
            target.mkdir(parents=True, exist_ok=True)
        else:
            raise ToolError(f"Repository directory not found: {name}")
    if require_git and not (target / ".git").exists():
        raise ToolError(f"Git repository not found: {name}")
    return target


def _prefix_repo_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", (name or "").strip()).strip("-.")[:64]
    if not clean:
        raise ToolError("Invalid repository name")
    prefix = os.environ.get("GITHUB_REPO_PREFIX", "ai-").strip()
    if prefix and not clean.lower().startswith(prefix.lower()):
        clean = f"{prefix}{clean}"
    return clean


def _is_sensitive_name(path_str: str) -> bool:
    bn = Path(path_str).name.lower()
    if bn == ".env.example":
        return False
    return any(fnmatch.fnmatch(bn, pat) for pat in SENSITIVE_PATTERNS)


def _run_git(cwd: Path, args: list[str], timeout: int = 30, extra_auth_token: str | None = None) -> str:
    cmd = ["git"]
    if extra_auth_token:
        # Inject PAT strictly in-memory for this invocation; never persisted to .git/config.
        b64 = base64.b64encode(f"x-access-token:{extra_auth_token}".encode("utf-8")).decode("ascii")
        cmd += ["-c", f"http.https://github.com/.extraHeader=AUTHORIZATION: basic {b64}"]
    cmd += args
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"git command timed out after {timeout}s") from exc
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    if extra_auth_token:
        out = out.replace(extra_auth_token, "[REDACTED]")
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
def init_repo(repo: str, default_branch: str = "main") -> str:
    """Initialize a local git repo inside WORKSPACES_ROOT/<repo> with a safe .gitignore."""
    if not BRANCH_RE.fullmatch(default_branch) or ".." in default_branch:
        raise ToolError("Invalid branch name")
    cwd = _repo_dir(repo, require_git=False, create=True)
    gitignore = cwd / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text(".env\n.env.*\n*.key\n*.pem\n*.db\n__pycache__/\nnode_modules/\n.venv/\n", encoding="utf-8")
    if (cwd / ".git").exists():
        return "Already a git repository."
    out = _run_git(cwd, ["init", "-b", default_branch])
    _run_git(cwd, ["config", "user.name", "AI Software Company"])
    _run_git(cwd, ["config", "user.email", "agents@agent-hub.local"])
    return out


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
def create_github_repo(name: str, ctx: Context, description: str = "", private: bool = True) -> dict:
    """Create a GitHub repository via REST API (defaults private=True; applies GITHUB_REPO_PREFIX)."""
    default_priv = os.environ.get("GITHUB_DEFAULT_PRIVATE", "true").strip().lower() == "true"
    use_private = True if (default_priv and private is not False) else bool(private)
    repo_name = _prefix_repo_name(name)
    data = _github_request(
        ctx,
        "POST",
        "/user/repos",
        json={"name": repo_name, "description": (description or "")[:300], "private": use_private, "auto_init": False},
    )
    return {
        "ok": True,
        "name": data.get("name", repo_name),
        "owner": (data.get("owner") or {}).get("login", ""),
        "full_name": data.get("full_name", ""),
        "private": data.get("private", use_private),
        "html_url": data.get("html_url", ""),
        "clone_url": data.get("clone_url", ""),
    }


@mcp.tool()
def set_github_remote(repo: str, owner: str, github_repo: str, remote: str = "origin") -> str:
    """Configure a clean token-less HTTPS GitHub remote URL (no credentials written to .git/config)."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", owner) or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", github_repo):
        raise ToolError("Invalid GitHub owner or repo name")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", remote):
        raise ToolError("Invalid remote name")
    cwd = _repo_dir(repo)
    url = f"https://github.com/{owner}/{github_repo}.git"
    try:
        _run_git(cwd, ["remote", "set-url", remote, url])
    except ToolError:
        _run_git(cwd, ["remote", "add", remote, url])
    return f"Remote {remote} -> {url}"


@mcp.tool()
def get_pull_request(owner: str, repo: str, pull_number: int, ctx: Context) -> dict:
    """Inspect a GitHub pull request's status, mergeability, and diff summary."""
    data = _github_request(
        ctx,
        "GET",
        f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{int(pull_number)}",
    )
    return {
        "number": data.get("number"),
        "state": data.get("state"),
        "title": data.get("title"),
        "html_url": data.get("html_url"),
        "merged": bool(data.get("merged")),
        "mergeable": data.get("mergeable"),
        "changed_files": data.get("changed_files"),
        "additions": data.get("additions"),
        "deletions": data.get("deletions"),
        "head": (data.get("head") or {}).get("ref"),
        "base": (data.get("base") or {}).get("ref"),
    }


@mcp.tool()
def list_pull_requests(owner: str, repo: str, ctx: Context, state: str = "open") -> list[dict]:
    """List pull requests for a GitHub repo."""
    st = state if state in ("open", "closed", "all") else "open"
    data = _github_request(
        ctx,
        "GET",
        f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls",
        params={"state": st, "per_page": 20},
    )
    if not isinstance(data, list):
        return []
    return [
        {
            "number": p.get("number"), "title": p.get("title"), "state": p.get("state"),
            "html_url": p.get("html_url"), "head": (p.get("head") or {}).get("ref"),
            "base": (p.get("base") or {}).get("ref"),
        }
        for p in data
    ]


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def push_branch(repo: str, branch: str, ctx: Context, remote: str = "origin") -> str:
    """Push a local branch to remote using transient in-memory token header (requires approval on non-AI repos)."""
    if not BRANCH_RE.fullmatch(branch) or ".." in branch:
        raise ToolError("Invalid branch name")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", remote):
        raise ToolError("Invalid remote name")
    creds = credentials_from(ctx)
    token = str(creds.get("token", "")).strip()
    if not token:
        raise ToolError(f"{AUTH_FAILED}: GitHub token missing")
    return _run_git(_repo_dir(repo), ["push", "-u", remote, branch], timeout=60, extra_auth_token=token)


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def delete_branch(repo: str, branch: str) -> str:
    """Delete a local branch (requires approval)."""
    if not BRANCH_RE.fullmatch(branch) or ".." in branch or branch in ("main", "master"):
        raise ToolError("Refusing to delete protected or invalid branch")
    return _run_git(_repo_dir(repo), ["branch", "-D", branch])


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def create_pull_request(owner: str, repo: str, title: str, head: str, base: str, body: str, ctx: Context) -> dict:
    """Open a GitHub pull request (requires approval on non-AI repos)."""
    data = _github_request(
        ctx,
        "POST",
        f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls",
        json={"title": title, "head": head, "base": base, "body": body},
    )
    return {
        "ok": True,
        "number": data.get("number"),
        "html_url": data.get("html_url", ""),
        "state": data.get("state", "open"),
        "title": data.get("title", title),
    }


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
