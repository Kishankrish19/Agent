"""Scoped Preview Hosting MCP server (loopback 127.0.0.1:18000-18099 -> Caddy /apps/{slug}/).

- Static HTML/CSS/JS sites serve directly from WORKSPACES_ROOT/<repo>/<subdir> (0 MB idle RAM).
- Backend processes only bind 127.0.0.1 inside [PREVIEW_PORT_MIN, PREVIEW_PORT_MAX],
  run with `nice -n 10`, enforce MAX_ACTIVE_PREVIEWS, and never open OCI/firewall ports.
- Every preview receives an unguessable access token hashed with SHA-256 in Postgres `app_previews`.
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import psycopg
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
RESERVED_PORTS = frozenset(
    {22, 80, 443, 3478, 5349, 5432, 5555, 6379, 7880, 7881, 8000, 8080, 8088, 11434, 51820}
)
ALLOWED_PROCESS_PREFIXES = (
    ("python", "-m", "http.server"),
    ("python3", "-m", "http.server"),
    ("python", "-m", "uvicorn"),
    ("uvicorn",),
    ("node",),
)

mcp = MCPServer("preview", log_level="WARNING")


def _root() -> Path:
    raw = os.environ.get("WORKSPACES_ROOT", "").strip()
    root = Path(raw).resolve() if raw else (Path(__file__).resolve().parent.parent / "workspaces").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _port_bounds() -> tuple[int, int]:
    lo = int(os.environ.get("PREVIEW_PORT_MIN", "18000"))
    hi = int(os.environ.get("PREVIEW_PORT_MAX", "18099"))
    if lo < 1024 or hi > 65000 or lo > hi:
        raise ToolError("Invalid PREVIEW_PORT_MIN/MAX range")
    return lo, hi


def _max_active() -> int:
    return max(1, min(20, int(os.environ.get("MAX_ACTIVE_PREVIEWS", "5"))))


def _ttl_hours() -> int:
    return max(1, min(720, int(os.environ.get("PREVIEW_TTL_HOURS", "72"))))


def _public_base() -> str:
    return os.environ.get("API_PUBLIC_BASE_URL", "https://api-agent.flicks.dpdns.org").strip().rstrip("/")


def _dsn() -> str:
    return os.environ.get("POSTGRES_DSN", "").strip()


def _sanitize_slug(raw: str, fallback: str) -> str:
    cand = re.sub(r"[^a-z0-9]+", "-", (raw or fallback).lower()).strip("-")[:40]
    if not cand or not SLUG_RE.fullmatch(cand):
        raise ToolError(f"Invalid preview slug: {raw!r}")
    return cand


def _resolve_dir(repo: str, subdir: str = ".") -> Path:
    root = _root()
    name = (repo or "").strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name or name.startswith("_"):
        raise ToolError("repo must be a single project directory inside WORKSPACES_ROOT")
    base = (root / name).resolve(strict=False)
    if not base.is_relative_to(root) or not base.exists():
        raise ToolError(f"Workspace repo not found: {name}")
    sub = (subdir or ".").strip().replace("\\", "/")
    if sub.startswith("/") or ".." in Path(sub).parts:
        raise ToolError("subdir must stay relative inside the repo")
    target = (base / sub).resolve(strict=False)
    if not target.is_relative_to(base) or not target.is_dir():
        raise ToolError(f"Directory not found inside repo: {sub}")
    return target


def _port_free(port: int) -> bool:
    if port in RESERVED_PORTS:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _db_conn():
    dsn = _dsn()
    if not dsn:
        raise ToolError("POSTGRES_DSN not configured for preview registry")
    return psycopg.connect(dsn, autocommit=True)


def _used_ports_from_db() -> set[int]:
    if not _dsn():
        return set()
    with _db_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT port FROM app_previews WHERE status = 'active' AND port IS NOT NULL")
        return {int(r[0]) for r in cur.fetchall()}


def _pick_port() -> int:
    lo, hi = _port_bounds()
    used = _used_ports_from_db()
    for port in range(lo, hi + 1):
        if port not in used and _port_free(port):
            return port
    raise ToolError(f"No free preview ports available in {lo}-{hi}")


def _is_allowed_command(argv: list[str]) -> bool:
    if not argv:
        return False
    for prefix in ALLOWED_PROCESS_PREFIXES:
        if len(argv) >= len(prefix) and tuple(argv[: len(prefix)]) == prefix:
            return True
    return False


def _kill_pid(pid: int | None) -> None:
    if not pid or pid <= 1:
        return
    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(0.4)
        os.kill(pid, 0)
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


@mcp.tool()
def allocate_port() -> dict[str, Any]:
    """Allocate a free loopback-only port in PREVIEW_PORT_MIN..PREVIEW_PORT_MAX."""
    return {"port": _pick_port(), "bind_host": "127.0.0.1"}


@mcp.tool()
def deploy_static(repo: str, subdir: str = ".", slug: str = "", task_id: str = "", user_id: str = "me") -> dict[str, Any]:
    """Register a static HTML/CSS/JS build inside WORKSPACES_ROOT (0 MB idle RAM, HTTPS proxy)."""
    target_dir = _resolve_dir(repo, subdir)
    index_file = target_dir / "index.html"
    if not index_file.exists():
        raise ToolError(f"No index.html found in {target_dir.relative_to(_root())}")

    final_slug = _sanitize_slug(slug, repo)
    raw_token = secrets.token_urlsafe(18)
    tok_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    public_url = f"{_public_base()}/apps/{final_slug}/?t={raw_token}"
    rel_dir = str(target_dir.relative_to(_root())).replace("\\", "/")
    expires_at = datetime.now(timezone.utc) + timedelta(hours=_ttl_hours())

    with _db_conn() as conn, conn.cursor() as cur:
        valid_tid = task_id or None
        if valid_tid:
            cur.execute("SELECT 1 FROM tasks WHERE id = %s", (valid_tid,))
            if cur.fetchone() is None:
                valid_tid = None
        cur.execute(
            """
            INSERT INTO app_previews (
                slug, user_id, task_id, mode, port, pid, entry_dir, command,
                access_token_sha256, public_url, status, expires_at, updated_at
            ) VALUES (%s,%s,%s,'static',NULL,NULL,%s,NULL,%s,%s,'active',%s,NOW())
            ON CONFLICT (slug) DO UPDATE SET
                task_id = COALESCE(EXCLUDED.task_id, app_previews.task_id),
                mode = 'static',
                port = NULL,
                pid = NULL,
                entry_dir = EXCLUDED.entry_dir,
                command = NULL,
                access_token_sha256 = EXCLUDED.access_token_sha256,
                public_url = EXCLUDED.public_url,
                status = 'active',
                expires_at = EXCLUDED.expires_at,
                updated_at = NOW()
            """,
            (final_slug, user_id, valid_tid, rel_dir, tok_hash, public_url, expires_at),
        )
    return {
        "ok": True,
        "slug": final_slug,
        "mode": "static",
        "port": None,
        "entry_dir": rel_dir,
        "url": public_url,
        "status": "active",
        "expires_at": expires_at.isoformat(),
    }


@mcp.tool()
def deploy_process(
    repo: str,
    command: str,
    slug: str = "",
    port: int = 0,
    task_id: str = "",
    user_id: str = "me",
) -> dict[str, Any]:
    """Start an allowlisted loopback-only preview server (127.0.0.1:180xx, nice -n 10, TTL-capped)."""
    target_dir = _resolve_dir(repo, ".")
    argv = shlex.split(command or "")
    if not _is_allowed_command(argv):
        raise ToolError("Command not allowed. Use python -m http.server, uvicorn, or node.")
    lo, hi = _port_bounds()
    chosen_port = int(port) if port else _pick_port()
    if chosen_port < lo or chosen_port > hi or chosen_port in RESERVED_PORTS:
        raise ToolError(f"Port {chosen_port} outside safe preview pool {lo}-{hi}")
    if not _port_free(chosen_port):
        chosen_port = _pick_port()

    final_slug = _sanitize_slug(slug, repo)
    with _db_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM app_previews WHERE status = 'active' AND mode = 'process' AND slug <> %s", (final_slug,))
        active_cnt = int(cur.fetchone()[0])
        if active_cnt >= _max_active():
            raise ToolError(f"Max active process previews ({_max_active()}) reached; stop one first.")
        cur.execute("SELECT pid FROM app_previews WHERE slug = %s", (final_slug,))
        old = cur.fetchone()
        if old and old[0]:
            _kill_pid(int(old[0]))

    # Resolve python binary to current venv interpreter.
    if argv[0] in ("python", "python3"):
        argv[0] = sys.executable
    elif argv[0] == "uvicorn" and shutil.which("uvicorn") is None:
        venv_uv = Path(sys.executable).parent / "uvicorn"
        if venv_uv.exists():
            argv[0] = str(venv_uv)

    # Substitute {port} placeholder if provided; always bind 127.0.0.1.
    argv = [a.replace("{port}", str(chosen_port)) for a in argv]
    if "http.server" in argv and "--bind" not in argv:
        argv += [str(chosen_port), "--bind", "127.0.0.1"] if argv[-1] == "http.server" else ["--bind", "127.0.0.1"]

    full_argv = ["nice", "-n", "10", *argv] if (os.name == "posix" and shutil.which("nice")) else argv
    env = {**os.environ, "PORT": str(chosen_port), "HOST": "127.0.0.1", "OMP_NUM_THREADS": "1"}
    proc = subprocess.Popen(
        full_argv,
        cwd=str(target_dir),
        shell=False,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    # Probe local health up to 8 seconds.
    healthy = False
    http_status = 0
    for _ in range(16):
        if proc.poll() is not None:
            break
        try:
            r = httpx.get(f"http://127.0.0.1:{chosen_port}/", timeout=1.0, follow_redirects=False)
            http_status = r.status_code
            if r.status_code < 500:
                healthy = True
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.5)

    if not healthy:
        _kill_pid(proc.pid)
        raise ToolError(f"Preview server failed local health check on 127.0.0.1:{chosen_port} (status={http_status})")

    raw_token = secrets.token_urlsafe(18)
    tok_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    public_url = f"{_public_base()}/apps/{final_slug}/?t={raw_token}"
    rel_dir = str(target_dir.relative_to(_root())).replace("\\", "/")
    expires_at = datetime.now(timezone.utc) + timedelta(hours=_ttl_hours())

    with _db_conn() as conn, conn.cursor() as cur:
        valid_tid = task_id or None
        if valid_tid:
            cur.execute("SELECT 1 FROM tasks WHERE id = %s", (valid_tid,))
            if cur.fetchone() is None:
                valid_tid = None
        cur.execute(
            """
            INSERT INTO app_previews (
                slug, user_id, task_id, mode, port, pid, entry_dir, command,
                access_token_sha256, public_url, status, expires_at, updated_at
            ) VALUES (%s,%s,%s,'process',%s,%s,%s,%s,%s,%s,'active',%s,NOW())
            ON CONFLICT (slug) DO UPDATE SET
                task_id = COALESCE(EXCLUDED.task_id, app_previews.task_id),
                mode = 'process',
                port = EXCLUDED.port,
                pid = EXCLUDED.pid,
                entry_dir = EXCLUDED.entry_dir,
                command = EXCLUDED.command,
                access_token_sha256 = EXCLUDED.access_token_sha256,
                public_url = EXCLUDED.public_url,
                status = 'active',
                expires_at = EXCLUDED.expires_at,
                updated_at = NOW()
            """,
            (final_slug, user_id, valid_tid, chosen_port, proc.pid, rel_dir, command[:300], tok_hash, public_url, expires_at),
        )
    return {
        "ok": True,
        "slug": final_slug,
        "mode": "process",
        "port": chosen_port,
        "pid": proc.pid,
        "http_status": http_status,
        "url": public_url,
        "status": "active",
        "expires_at": expires_at.isoformat(),
    }


@mcp.tool()
def health_check(slug: str) -> dict[str, Any]:
    """Verify a hosted preview is alive and returns HTTP < 400 (or static index.html exists)."""
    final_slug = _sanitize_slug(slug, "app")
    with _db_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT mode, port, entry_dir, public_url, status FROM app_previews WHERE slug = %s",
            (final_slug,),
        )
        row = cur.fetchone()
    if not row:
        raise ToolError(f"Preview not found: {final_slug}")
    mode, port, entry_dir, public_url, status = row
    if status != "active":
        return {"ok": False, "slug": final_slug, "status": status, "url": public_url}
    if mode == "static":
        target = (_root() / entry_dir / "index.html").resolve()
        ok = target.is_relative_to(_root()) and target.exists()
        size = target.stat().st_size if ok else 0
        return {"ok": ok, "slug": final_slug, "mode": "static", "http_status": 200 if ok else 404, "bytes": size, "url": public_url}
    try:
        r = httpx.get(f"http://127.0.0.1:{int(port)}/", timeout=3.0)
        return {
            "ok": r.status_code < 400,
            "slug": final_slug,
            "mode": "process",
            "port": port,
            "http_status": r.status_code,
            "bytes": len(r.content),
            "url": public_url,
        }
    except httpx.HTTPError as exc:
        return {"ok": False, "slug": final_slug, "mode": "process", "port": port, "error": type(exc).__name__, "url": public_url}


@mcp.tool()
def list_previews() -> list[dict[str, Any]]:
    """List hosted previews registered in app_previews."""
    with _db_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT slug, mode, port, status, public_url, github_url, entry_dir
            FROM app_previews ORDER BY updated_at DESC LIMIT 30
            """
        )
        return [
            {
                "slug": r[0], "mode": r[1], "port": r[2], "status": r[3],
                "url": r[4], "github_url": r[5], "entry_dir": r[6],
            }
            for r in cur.fetchall()
        ]


@mcp.tool()
def stop_preview(slug: str) -> dict[str, Any]:
    """Stop a hosted preview process and mark its record stopped."""
    final_slug = _sanitize_slug(slug, "app")
    with _db_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT pid FROM app_previews WHERE slug = %s", (final_slug,))
        row = cur.fetchone()
        if not row:
            raise ToolError(f"Preview not found: {final_slug}")
        if row[0]:
            _kill_pid(int(row[0]))
        cur.execute("UPDATE app_previews SET status = 'stopped', pid = NULL, updated_at = NOW() WHERE slug = %s", (final_slug,))
    return {"ok": True, "slug": final_slug, "status": "stopped"}


if __name__ == "__main__":
    mcp.run()
