"""Token-budgeted shared-context memory injector sized safely for freellmapi's 26,214 floor."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from .observability import start_span

CONTEXT_FLOOR_TOKENS = 26214
TRUNCATION_MARKER = "\n...[truncated]"


def estimate_tokens(text: str) -> int:
    """Zero-dependency conservative token estimate (~3.5 chars/token)."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.5)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    total = 8  # role / framing overhead
    content = msg.get("content")
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif content is not None:
        total += estimate_tokens(json.dumps(content, ensure_ascii=False))
    if msg.get("tool_calls"):
        total += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


def truncate_to_tokens(text: str, budget_tokens: int) -> tuple[str, bool]:
    if budget_tokens <= 0:
        return "", bool(text)
    if estimate_tokens(text) <= budget_tokens:
        return text, False
    marker_chars = len(TRUNCATION_MARKER)
    max_chars = max(0, int(budget_tokens * 3.5) - marker_chars)
    if max_chars == 0:
        return TRUNCATION_MARKER.strip(), True
    return text[:max_chars].rstrip() + TRUNCATION_MARKER, True


def trim_messages_to_budget(messages: list[dict[str, Any]], budget_tokens: int) -> tuple[list[dict[str, Any]], int, bool]:
    """Keep the most recent messages within budget, always starting at a user turn."""
    if not messages:
        return [], 0, False
    total = sum(estimate_message_tokens(m) for m in messages)
    if total <= budget_tokens:
        return list(messages), total, False

    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not user_indices:
        kept = messages[-1:]
        return kept, sum(estimate_message_tokens(m) for m in kept), True

    for start in user_indices:
        candidate = messages[start:]
        cand_tokens = sum(estimate_message_tokens(m) for m in candidate)
        if cand_tokens <= budget_tokens:
            return candidate, cand_tokens, True

    # Even the latest user turn exceeds budget: keep from the last user turn and clamp oversized content.
    tail = [dict(m) for m in messages[user_indices[-1]:]]
    per_msg = max(64, budget_tokens // max(1, len(tail)))
    for m in tail:
        if isinstance(m.get("content"), str) and estimate_tokens(m["content"]) > per_msg:
            m["content"], _ = truncate_to_tokens(m["content"], per_msg)
    return tail, sum(estimate_message_tokens(m) for m in tail), True


@dataclass(frozen=True)
class MemoryBudget:
    context_tokens: int
    history_tokens: int
    prompt_reserve: int
    tool_reserve: int
    completion_reserve: int

    @property
    def ceiling_tokens(self) -> int:
        return (
            self.context_tokens
            + self.history_tokens
            + self.prompt_reserve
            + self.tool_reserve
            + self.completion_reserve
        )


def budget_for_mode(settings, mode: str) -> MemoryBudget:
    if mode == "voice":
        return MemoryBudget(
            context_tokens=getattr(settings, "context_budget_voice", 2200),
            history_tokens=getattr(settings, "history_budget_voice", 2000),
            prompt_reserve=400,
            tool_reserve=600,
            completion_reserve=1500,
        )
    return MemoryBudget(
        context_tokens=getattr(settings, "context_budget_work", 5500),
        history_tokens=getattr(settings, "history_budget_work", 6500),
        prompt_reserve=700,
        tool_reserve=4000,
        completion_reserve=4000,
    )


def format_task_digest(tasks: list[dict[str, Any]]) -> str:
    if not tasks:
        return ""
    lines = []
    for t in tasks:
        deps = ",".join(t.get("depends_on") or [])
        dep_str = f" deps=[{deps}]" if deps else ""
        branch_str = f" branch={t['branch']}" if t.get("branch") else ""
        blk_str = f" blocker={t['blocker_reason']}" if t.get("blocker_reason") else ""
        lines.append(
            f"- {t['id']} [{t['status']}] ({t['owner_role']}) {t['title']}{dep_str}{branch_str}{blk_str}"
        )
    return "\n".join(lines)


@dataclass
class AssembledContext:
    context_text: str
    context_tokens: int
    history: list[dict[str, Any]]
    history_tokens: int
    slices_included: list[str]
    truncated: bool
    fts_hits: int
    task_digest: str


class MemoryInjector:
    """Assemble priority-ordered, token-budgeted shared context from PostgreSQL/SQLite."""

    def __init__(self, settings):
        self.settings = settings

    async def build(
        self,
        store,
        *,
        user_id: str,
        session_id: str,
        project_key: str,
        query: str,
        mode: str = "work",
        messages: list[dict[str, Any]] | None = None,
    ) -> AssembledContext:
        budget = budget_for_mode(self.settings, mode)
        with start_span(
            "memory.inject",
            {
                "memory.mode": mode,
                "memory.budget_tokens": budget.context_tokens,
                "memory.ceiling_tokens": budget.ceiling_tokens,
                "memory.project_key": project_key,
            },
        ) as span:
            pinned: list[dict[str, Any]] = []
            briefs: list[dict[str, Any]] = []
            pending_approvals: list[dict[str, Any]] = []
            tasks: list[dict[str, Any]] = []
            summary = ""
            fts_rows: list[dict[str, Any]] = []

            if hasattr(store, "load_memory_snapshot"):
                snap = await store.load_memory_snapshot(
                    user_id=user_id,
                    session_id=session_id,
                    project_key=project_key,
                    query=query,
                )
                pinned = snap.get("pinned", [])
                briefs = snap.get("briefs", [])
                pending_approvals = snap.get("pending_approvals", [])
                tasks = snap.get("tasks", [])
                summary = snap.get("summary", "")
                fts_rows = snap.get("fts_hits", [])

            seen_ids = {m["id"] for m in pinned} | {m["id"] for m in briefs}
            fts_deduped = [m for m in fts_rows if m.get("id") not in seen_ids]
            blocked = [t for t in tasks if t.get("status") in ("blocked", "waiting_approval")]
            task_digest = format_task_digest(tasks)

            ordered_slices: list[tuple[str, str]] = []
            if pinned:
                ordered_slices.append(
                    ("pinned", "### Pinned Preferences & Invariants\n" + "\n".join(f"- {m['title']}: {m['content']}" for m in pinned))
                )
            if briefs:
                ordered_slices.append(
                    ("brief", "### Project Brief\n" + "\n".join(f"- {m['title']}: {m['content']}" for m in briefs))
                )
            if pending_approvals or blocked:
                lines = [
                    f"- APPROVAL {a['id']}: {a['app']}.{a['tool']} (status={a['status']})"
                    for a in pending_approvals
                ]
                lines += [
                    f"- BLOCKED {t['id']}: {t['title']} ({t.get('blocker_reason') or t['status']})"
                    for t in blocked
                ]
                ordered_slices.append(("approvals_blockers", "### Pending Approvals & Blockers\n" + "\n".join(lines)))
            if task_digest:
                ordered_slices.append(("task_dag", "### Active Task DAG\n" + task_digest))
            if summary:
                ordered_slices.append(("summary", "### Rolling Conversation Summary\n" + summary))
            if fts_deduped:
                ordered_slices.append(
                    ("fts_recall", "### Relevant Past Reports, Decisions & PA Notes\n" + "\n".join(f"- [{m['kind']}] {m['title']}: {m['content']}" for m in fts_deduped))
                )

            remaining = budget.context_tokens
            parts: list[str] = []
            included: list[str] = []
            truncated = False
            for name, body in ordered_slices:
                sep_cost = 1 if parts else 0
                if remaining - sep_cost <= 20:
                    truncated = True
                    break
                avail = remaining - sep_cost
                toks = estimate_tokens(body)
                if toks <= avail:
                    parts.append(body)
                    included.append(name)
                    remaining = avail - toks
                else:
                    clipped, _ = truncate_to_tokens(body, avail)
                    if clipped:
                        parts.append(clipped)
                        included.append(name)
                        remaining = max(0, avail - estimate_tokens(clipped))
                    truncated = True
                    break

            context_text = "\n\n".join(parts)
            if estimate_tokens(context_text) > budget.context_tokens:
                context_text, _ = truncate_to_tokens(context_text, budget.context_tokens)
                truncated = True
            context_tokens = estimate_tokens(context_text)
            history, history_tokens, hist_trunc = trim_messages_to_budget(messages or [], budget.history_tokens)
            any_trunc = truncated or hist_trunc

            span.set_attribute("memory.used_tokens", context_tokens)
            span.set_attribute("memory.history_tokens", history_tokens)
            span.set_attribute("memory.slices", ",".join(included))
            span.set_attribute("memory.truncated", any_trunc)
            span.set_attribute("memory.fts_hits", len(fts_deduped))

            return AssembledContext(
                context_text=context_text,
                context_tokens=context_tokens,
                history=history,
                history_tokens=history_tokens,
                slices_included=included,
                truncated=any_trunc,
                fts_hits=len(fts_deduped),
                task_digest=task_digest,
            )


async def maybe_refresh_summary(store, llm, *, user_id: str, session_id: str, messages: list[dict[str, Any]], threshold: int = 12) -> bool:
    """Refresh rolling session summary using auto:reliable when history grows past threshold."""
    if not hasattr(store, "set_session_summary") or len(messages) < threshold:
        return False
    convo = "\n".join(
        f"{m['role']}: {str(m.get('content', ''))[:400]}"
        for m in messages[-24:]
        if m.get("role") in ("user", "assistant") and m.get("content")
    )
    if not convo:
        return False
    res = await llm.chat_routed(
        [
            {"role": "system", "content": "Summarize key decisions, active goals, file paths, and blockers in <= 120 words. Plain text bullets only."},
            {"role": "user", "content": convo},
        ],
        tools=[],
        session_id=session_id,
        role="summarizer",
        max_tokens=220,
    )
    summary = (res.message.get("content") or "").strip()
    if not summary:
        return False
    await store.set_session_summary(user_id, session_id, summary)
    return True
