"""Serializable LangGraph state for AsyncPostgresSaver checkpointing."""
from __future__ import annotations

from typing import Any, TypedDict


class CompanyState(TypedDict, total=False):
    session_id: str
    user_id: str
    project_key: str
    repo_slug: str
    channel: str                  # http | voice | task_queue
    active_role: str              # voice_concierge | ceo | pm_supervisor | architect | coder | devops_deployer | qa_reviewer
    next_role: str                # routing target or "done" | "blocked"
    stage: str                    # intake | planning | architecture | coding | deploying | qa | ceo_review | done | blocked
    messages: list[dict[str, Any]]
    memory_context: str
    task_digest: str
    active_task_id: str | None
    task_goal: str
    requirement_brief: str        # compact higher-context -> lower-context brief
    work_order: dict[str, Any]    # CEO structured DAG / acceptance criteria
    evidence: dict[str, Any]      # build_ok, preview_url, http_status, qa_verdict, github_url, github_pr_url, github_pr_number
    child_task_ids: dict[str, str]
    callback_on_complete: bool
    create_github_repo: bool
    is_ai_repo: bool
    qa_bounces: int
    ceo_bounces: int
    escalation_rounds: int
    pending_escalation_id: str | None
    role_tool_calls: dict[str, int]
    boss_instructions: str
    step_count: int
    max_steps: int
    llm_call_count: int
    started_at_ts: float
    approved_call_ids: list[str]
    pending_action: dict[str, Any] | None
    callback_event: dict[str, Any] | None
    events: list[dict[str, Any]]
    final_reply: str
    last_model_routed: str
    trace_id: str | None
    handoff_note: str