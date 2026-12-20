"""Serializable LangGraph state for AsyncPostgresSaver checkpointing."""
from __future__ import annotations

from typing import Any, TypedDict


class CompanyState(TypedDict, total=False):
    session_id: str
    user_id: str
    project_key: str
    channel: str                  # http | voice | task_queue
    active_role: str              # voice_concierge | pm_supervisor | architect | coder | qa_reviewer
    next_role: str                # routing target or "done" | "blocked"
    messages: list[dict[str, Any]]
    memory_context: str
    task_digest: str
    active_task_id: str | None
    task_goal: str
    qa_bounces: int
    step_count: int
    max_steps: int
    approved_call_ids: list[str]
    pending_action: dict[str, Any] | None
    callback_event: dict[str, Any] | None
    events: list[dict[str, Any]]
    final_reply: str
    last_model_routed: str
    trace_id: str | None
    handoff_note: str
