"""Durable per-agent work report writer (markdown on disk + PostgreSQL + RAG memory)."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

log = logging.getLogger("agent.reports")

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_seg(val: str) -> str:
    return _SAFE_ID_RE.sub("-", (val or "item").strip()).strip("-")[:64] or "item"


def write_report_markdown(
    workspaces_root: Path,
    *,
    task_id: str,
    agent_role: str,
    stage: str,
    verdict: str,
    title: str,
    summary: str,
    details_md: str = "",
) -> str | None:
    """Write a readable markdown report strictly inside WORKSPACES_ROOT/_reports/<task_id>/."""
    try:
        root = Path(workspaces_root).resolve()
        rep_dir = (root / "_reports" / _safe_seg(task_id)).resolve()
        if not rep_dir.is_relative_to(root):
            return None
        rep_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(rep_dir.glob("*.md"))
        seq = len(existing) + 1
        fname = f"{seq:02d}_{_safe_seg(agent_role)}_{_safe_seg(verdict)}.md"
        target = (rep_dir / fname).resolve()
        if not target.is_relative_to(rep_dir):
            return None
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        lines = [
            f"# {title}",
            "",
            f"- **Task:** `{task_id}`",
            f"- **Role:** `{agent_role}`",
            f"- **Stage:** `{stage}`",
            f"- **Verdict:** `{verdict}`",
            f"- **Timestamp:** {ts}",
            "",
            "## Summary",
            summary.strip(),
        ]
        if details_md.strip():
            lines += ["", "## Details", details_md.strip()]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(target.relative_to(root)).replace("\\", "/")
    except Exception as exc:
        log.warning("Failed writing report markdown: %s", type(exc).__name__)
        return None


async def record_work_report(
    store,
    workspaces_root: Path,
    *,
    user_id: str,
    task_id: str | None,
    project_key: str,
    agent_role: str,
    stage: str,
    verdict: str,
    title: str,
    summary: str,
    details_md: str = "",
    also_embed_memory: bool = True,
) -> str | None:
    rel_path = None
    if task_id:
        rel_path = write_report_markdown(
            workspaces_root,
            task_id=task_id,
            agent_role=agent_role,
            stage=stage,
            verdict=verdict,
            title=title,
            summary=summary,
            details_md=details_md,
        )
    if not hasattr(store, "add_work_report"):
        return None
    try:
        return await store.add_work_report(
            user_id=user_id,
            task_id=task_id,
            project_key=project_key or "global",
            agent_role=agent_role,
            stage=stage,
            verdict=verdict,
            title=title[:180],
            summary=summary[:2500],
            markdown_path=rel_path,
            also_embed_memory=also_embed_memory,
        )
    except Exception as exc:
        log.warning("Failed persisting work_report: %s", type(exc).__name__)
        return None
