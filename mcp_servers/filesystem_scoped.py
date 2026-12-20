"""Scoped filesystem MCP server jailed strictly to WORKSPACES_ROOT.

Blocks path traversal (..), symlink escapes, and sensitive secret/key/DB files.
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

MAX_OUTPUT_CHARS = 6000
BLOCKED_DIR_NAMES = frozenset({".git", ".venv", "node_modules", "__pycache__"})
SENSITIVE_PATTERNS = (
    ".env",
    ".env.*",
    "*.key",
    "*.pem",
    "*.p12",
    "*.pfx",
    "*.db",
    "*.db-*",
    "*.sqlite",
    "*.sqlite3",
    "id_rsa*",
    "id_ed25519*",
)

mcp = MCPServer("fs", log_level="WARNING")


def _root() -> Path:
    raw = os.environ.get("WORKSPACES_ROOT", "").strip()
    if not raw:
        raw = str(Path(__file__).resolve().parent.parent / "workspaces")
    root = Path(raw).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _is_sensitive(path: Path) -> bool:
    name = path.name.lower()
    if name == ".env.example":
        return False
    if any(fnmatch.fnmatch(name, pat) for pat in SENSITIVE_PATTERNS):
        return True
    parts = [p.lower() for p in path.parts]
    if ".git" in parts and name in ("config", "credentials"):
        return True
    return False


def _resolve_safe(rel_path: str, *, allow_root: bool = False) -> Path:
    root = _root()
    raw = (rel_path or ".").strip()
    if not raw:
        raw = "."
    candidate = Path(raw)
    if candidate.is_absolute():
        target = candidate.resolve(strict=False)
    else:
        target = (root / candidate).resolve(strict=False)
    if not target.is_relative_to(root):
        raise ToolError("Access denied: path escapes WORKSPACES_ROOT")
    if target == root and not allow_root:
        raise ToolError("Refusing to modify WORKSPACES_ROOT itself")
    if _is_sensitive(target):
        raise ToolError(f"Access denied: sensitive file blocked ({target.name})")
    return target


@mcp.tool()
def list_dir(path: str = ".", max_entries: int = 100) -> dict:
    """List files and directories inside WORKSPACES_ROOT."""
    target = _resolve_safe(path, allow_root=True)
    if not target.exists():
        raise ToolError(f"Directory does not exist: {path}")
    if not target.is_dir():
        raise ToolError(f"Not a directory: {path}")
    root = _root()
    entries = []
    for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if item.name in BLOCKED_DIR_NAMES or _is_sensitive(item):
            continue
        resolved = item.resolve(strict=False)
        if not resolved.is_relative_to(root):
            continue
        entries.append({
            "name": item.name,
            "path": resolved.relative_to(root).as_posix(),
            "type": "dir" if item.is_dir() else "file",
            "size": item.stat().st_size if item.is_file() else None,
        })
        if len(entries) >= min(max(1, max_entries), 200):
            break
    return {"root": str(root), "entries": entries}


@mcp.tool()
def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read a line-ranged slice of a text file inside WORKSPACES_ROOT."""
    target = _resolve_safe(path)
    if not target.exists() or not target.is_file():
        raise ToolError(f"File not found: {path}")
    start = max(1, int(start_line))
    end = max(start, min(int(end_line), start + 400))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = lines[start - 1 : end]
    out = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, start=start))
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    return out or "(empty slice)"


@mcp.tool()
def search_text(query: str, path: str = ".", max_hits: int = 40) -> dict:
    """Case-insensitive substring search across text files in WORKSPACES_ROOT."""
    needle = (query or "").strip().lower()
    if not needle:
        raise ToolError("query must not be empty")
    base = _resolve_safe(path, allow_root=True)
    if not base.exists():
        raise ToolError(f"Path not found: {path}")
    root = _root()
    hits = []
    limit = min(max(1, int(max_hits)), 100)
    for cur_root, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = [d for d in sorted(dirs) if d not in BLOCKED_DIR_NAMES]
        for fname in sorted(files):
            fp = Path(cur_root) / fname
            resolved = fp.resolve(strict=False)
            if not resolved.is_relative_to(root) or _is_sensitive(fp):
                continue
            try:
                if fp.stat().st_size > 1_000_000:
                    continue
                content = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if needle in line.lower():
                    hits.append({
                        "path": resolved.relative_to(root).as_posix(),
                        "line": line_no,
                        "text": line[:200],
                    })
                    if len(hits) >= limit:
                        return {"query": query, "hits": hits, "truncated": True}
    return {"query": query, "hits": hits, "truncated": False}


@mcp.tool()
def write_file(path: str, content: str) -> dict:
    """Create or overwrite a text file inside WORKSPACES_ROOT."""
    target = _resolve_safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.parent.resolve().is_relative_to(_root()):
        raise ToolError("Access denied: parent escapes WORKSPACES_ROOT")
    target.write_text(content, encoding="utf-8")
    return {"ok": True, "path": target.relative_to(_root()).as_posix(), "bytes": len(content.encode("utf-8"))}


@mcp.tool()
def edit_file(path: str, target_text: str, replacement_text: str) -> dict:
    """Replace an exact snippet inside a file in WORKSPACES_ROOT."""
    target = _resolve_safe(path)
    if not target.exists() or not target.is_file():
        raise ToolError(f"File not found: {path}")
    raw = target.read_text(encoding="utf-8")
    count = raw.count(target_text)
    if count == 0:
        raise ToolError("target_text not found in file")
    updated = raw.replace(target_text, replacement_text)
    target.write_text(updated, encoding="utf-8")
    return {"ok": True, "path": target.relative_to(_root()).as_posix(), "replacements": count}


@mcp.tool(annotations=ToolAnnotations(destructive_hint=True))
def delete_file(path: str) -> dict:
    """Permanently delete a file inside WORKSPACES_ROOT (requires approval)."""
    target = _resolve_safe(path)
    if not target.exists():
        raise ToolError(f"File not found: {path}")
    if target.is_dir():
        raise ToolError("Refusing to delete directories")
    target.unlink()
    return {"ok": True, "deleted": target.relative_to(_root()).as_posix()}


if __name__ == "__main__":
    mcp.run()
