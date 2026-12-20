"""Five specialist worker nodes (AntiGravity pattern) with strict per-role tool allowlists.

Each node executes AT MOST ONE LLM call or ONE tool call per LangGraph step so that:
- AsyncPostgresSaver checkpoints every step cleanly.
- Resuming after interrupt() NEVER replays an already-executed MCP mutation.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any

from langgraph.types import interrupt

from ..loop import AUTH_FAILED_MARKER, MAX_TOOL_RESULT_CHARS, answer_call, unanswered_calls
from ..memory import estimate_tokens, truncate_to_tokens
from ..observability import current_trace_id, redact_dict
from .supervisor import emit_callback_with_dedupe

log = logging.getLogger("agent.graph.workers")

ROLE_PROMPTS: dict[str, str] = {
    "voice_concierge": (
        "You are the concise English-only voice concierge for an autonomous AI software company. "
        "Keep answers short, natural, spoken-friendly (1-3 sentences, no markdown code blocks). "
        "You can check tasks, pause/resume/cancel tasks, or enqueue engineering tasks. "
        "If the user asks for actual code edits, design, debugging, or review, call handoff_to_supervisor."
    ),
    "architect": (
        "You are the Principal Architect. Inspect repositories and database schema read-only, "
        "produce concise technical specs and acceptance criteria, and persist key decisions via write_decision. "
        "Never claim changes were coded unless coder executes them."
    ),
    "coder": (
        "You are the Senior Software Engineer. Implement changes inside workspaces/<repo> on a feature branch, "
        "run allowlisted checks/tests via build.run_allowlisted, and commit locally (never stage .env or keys). "
        "Never fabricate tool results."
    ),
    "qa_reviewer": (
        "You are the QA & Code Reviewer. Inspect git_diff, read modified files, and run allowlisted tests. "
        "Conclude clearly with QA_PASS if all acceptance criteria pass, or QA_FAIL: <concise reason> if anything fails."
    ),
}

# Least-privilege MCP tool allowlists per role.
ROLE_TOOL_ALLOWLIST: dict[str, dict[str, list[str]]] = {
    "voice_concierge": {},  # synthetic control tools only; no fs/git/pg/build direct mutations
    "architect": {
        "fs": ["list_dir", "read_file", "search_text"],
        "git": ["git_status", "git_diff", "git_log"],
        "pg": ["list_tables", "describe_table", "query_readonly"],
    },
    "coder": {
        "fs": ["*"],
        "git": ["git_status", "git_diff", "git_log", "create_branch", "commit_changes", "push_branch", "delete_branch", "create_pull_request"],
        "build": ["run_allowlisted", "run_custom_command"],
    },
    "qa_reviewer": {
        "fs": ["list_dir", "read_file", "search_text"],
        "git": ["git_status", "git_diff", "git_log"],
        "pg": ["list_tables", "describe_table", "query_readonly"],
        "build": ["run_allowlisted"],
    },
}

SYNTHETIC_VOICE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_active_tasks",
            "description": "List the owner's queued, running, blocked, or waiting-approval tasks.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enqueue_task",
            "description": "Queue a new background software-engineering task for the AI company.",
            "parameters": {
                "type": "object",
                "required": ["title"],
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "repo_path": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_control",
            "description": "Pause, resume, or cancel a background task by task_id.",
            "parameters": {
                "type": "object",
                "required": ["task_id", "action"],
                "properties": {
                    "task_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["pause", "resume", "cancel"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "handoff_to_supervisor",
            "description": "Hand off this request to the PM supervisor and engineering team.",
            "parameters": {
                "type": "object",
                "required": ["goal"],
                "properties": {"goal": {"type": "string"}},
            },
        },
    },
]

SYNTHETIC_ARCHITECT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_decision",
            "description": "Persist an architectural decision or spec into shared_memories.",
            "parameters": {
                "type": "object",
                "required": ["title", "content"],
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "pinned": {"type": "boolean"},
                },
            },
        },
    }
]


def _deterministic_approval_id(session_id: str, call_id: str) -> str:
    digest = hashlib.sha256(f"{session_id}:{call_id}".encode("utf-8")).hexdigest()[:16]
    return f"ap_{digest}"


def _tools_for_role(hub, role: str) -> list[dict[str, Any]]:
    allow = ROLE_TOOL_ALLOWLIST.get(role)
    tools = hub.openai_tools(list(hub.apps), allowed_tools=allow) if allow else []
    if role == "voice_concierge":
        tools = [*SYNTHETIC_VOICE_TOOLS]
    elif role == "architect":
        tools = [*tools, *SYNTHETIC_ARCHITECT_TOOLS]
    return tools


async def _run_synthetic_tool(deps, state: dict[str, Any], name: str, arguments: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    extra_updates: dict[str, Any] = {}
    user_id = state["user_id"]
    if name == "list_active_tasks" and hasattr(deps.store, "list_tasks"):
        tasks = await deps.store.list_tasks(user_id, limit=15)
        compact = [
            {"id": t["id"], "title": t["title"], "status": t["status"], "owner_role": t["owner_role"]}
            for t in tasks
        ]
        return False, json.dumps(compact), extra_updates

    if name == "enqueue_task" and hasattr(deps.store, "create_task"):
        title = str(arguments.get("title") or "").strip()
        if not title:
            return True, "title is required", extra_updates
        tid = await deps.store.create_task(
            user_id=user_id,
            title=title,
            description=str(arguments.get("description") or ""),
            session_id=state["session_id"],
            repo_path=arguments.get("repo_path"),
        )
        return False, json.dumps({"ok": True, "task_id": tid}), extra_updates

    if name == "task_control" and hasattr(deps.store, "update_task_status"):
        tid = str(arguments.get("task_id") or "")
        action = str(arguments.get("action") or "")
        status_map = {"pause": "blocked", "resume": "queued", "cancel": "cancelled"}
        if action not in status_map or not tid:
            return True, "invalid task_id or action", extra_updates
        await deps.store.update_task_status(tid, status_map[action], user_id=user_id)
        return False, json.dumps({"ok": True, "task_id": tid, "status": status_map[action]}), extra_updates

    if name == "handoff_to_supervisor":
        goal = str(arguments.get("goal") or "").strip()
        extra_updates["task_goal"] = goal
        extra_updates["next_role"] = "pm_supervisor"
        extra_updates["handoff_note"] = f"Voice concierge handed off: {goal}"
        return False, f"Handed off to PM supervisor: {goal}", extra_updates

    if name == "write_decision" and hasattr(deps.store, "upsert_memory"):
        mid = await deps.store.upsert_memory(
            user_id=user_id,
            project_key=state.get("project_key", "global"),
            kind="decision",
            title=str(arguments.get("title") or "Decision"),
            content=str(arguments.get("content") or ""),
            pinned=bool(arguments.get("pinned", False)),
            source_task_id=state.get("active_task_id"),
        )
        return False, json.dumps({"ok": True, "memory_id": mid}), extra_updates

    return True, f"Unknown internal tool: {name}", extra_updates


def make_worker_node(deps, role: str):
    async def worker_node(state: dict[str, Any]) -> dict[str, Any]:
        session_id = state["session_id"]
        user_id = state["user_id"]
        task_id = state.get("active_task_id")
        step = int(state.get("step_count", 0)) + 1
        max_steps = int(state.get("max_steps", deps.settings.max_graph_steps))
        messages = [dict(m) for m in (state.get("messages") or [])]
        events = list(state.get("events") or [])
        approved_ids = list(state.get("approved_call_ids") or [])

        if step > max_steps:
            return {
                "step_count": step,
                "active_role": role,
                "next_role": "blocked",
                "final_reply": "Stopped: reached maximum orchestration steps.",
            }

        # 1. Execute at most ONE unanswered tool call per step (replay-safe across interrupts).
        pending_calls = unanswered_calls(messages)
        if pending_calls:
            call = pending_calls[0]
            call_id = call["id"]
            fname = call["function"]["name"]
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError
            except (ValueError, TypeError):
                temp = {"messages": messages}
                answer_call(temp, call, "Error: arguments were not a valid JSON object.")
                return {"step_count": step, "active_role": role, "next_role": role, "messages": temp["messages"]}

            if fname in {"list_active_tasks", "enqueue_task", "task_control", "handoff_to_supervisor", "write_decision"}:
                is_err, text, extra = await _run_synthetic_tool(deps, state, fname, arguments)
                temp = {"messages": messages}
                answer_call(temp, call, f"Error: {text}" if is_err else text)
                events.append({"type": "tool_result", "app": "internal", "tool": fname, "ok": not is_err})
                out: dict[str, Any] = {
                    "step_count": step,
                    "active_role": role,
                    "messages": temp["messages"],
                    "events": events,
                    "next_role": extra.pop("next_role", role),
                    **extra,
                }
                return out

            found = deps.hub.resolve(fname)
            if not found:
                temp = {"messages": messages}
                answer_call(temp, call, f"Error: there is no tool named {fname}.")
                return {"step_count": step, "active_role": role, "next_role": role, "messages": temp["messages"]}

            conn, tool = found
            app = conn.config.name

            # Enforce per-role allowlist even if model hallucinated a disallowed tool name.
            allowed_map = ROLE_TOOL_ALLOWLIST.get(role, {})
            if allowed_map is not None:
                import fnmatch
                pats = allowed_map.get(app)
                if not pats or not any(fnmatch.fnmatch(tool, p) for p in pats):
                    temp = {"messages": messages}
                    answer_call(temp, call, f"Error: role '{role}' is not permitted to call {app}.{tool}.")
                    return {"step_count": step, "active_role": role, "next_role": role, "messages": temp["messages"]}

            # Durable HITL approval interrupt (idempotent approval_id across checkpoint replay).
            if conn.needs_confirmation(tool) and call_id not in approved_ids:
                approval_id = _deterministic_approval_id(session_id, call_id)
                created = False
                if hasattr(deps.store, "create_approval"):
                    created = await deps.store.create_approval(
                        approval_id=approval_id,
                        user_id=user_id,
                        app=app,
                        tool=tool,
                        arguments=arguments,
                        session_id=session_id,
                        task_id=task_id,
                        call_id=call_id,
                    )
                if created:
                    if task_id and hasattr(deps.store, "update_task_status"):
                        await deps.store.update_task_status(task_id, "waiting_approval", owner_role=role)
                    await emit_callback_with_dedupe(
                        deps,
                        user_id=user_id,
                        task_id=task_id,
                        reason="approval_required",
                        urgency="high",
                        summary=f"Approval needed: {app}.{tool}",
                        approval_id=approval_id,
                    )
                payload = {
                    "type": "approval_required",
                    "approval_id": approval_id,
                    "app": app,
                    "tool": tool,
                    "arguments": redact_dict(arguments),
                    "call_id": call_id,
                    "task_id": task_id,
                }
                decision = interrupt(payload)
                approved = bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)
                if hasattr(deps.store, "resolve_approval"):
                    via = decision.get("decided_via", "http") if isinstance(decision, dict) else "http"
                    await deps.store.resolve_approval(user_id, approval_id, approved, decided_via=via)
                if not approved:
                    temp = {"messages": messages}
                    answer_call(temp, call, "Not run: the user declined this action.")
                    return {
                        "step_count": step,
                        "active_role": role,
                        "next_role": role,
                        "messages": temp["messages"],
                        "pending_action": None,
                    }
                approved_ids.append(call_id)
                if task_id and hasattr(deps.store, "update_task_status"):
                    await deps.store.update_task_status(task_id, "running", owner_role=role)

            # Credential vault interrupt (never exposes secret values to LLM).
            credentials = None
            if conn.needs_auth(tool):
                credentials = await deps.store.get_credentials(user_id, app)
                if credentials is None:
                    cred_payload = {
                        "type": "credentials_required",
                        "app": app,
                        "fields": conn.config.auth_fields,
                        "help": conn.config.auth_help,
                        "error": None,
                    }
                    supplied = interrupt(cred_payload)
                    if isinstance(supplied, dict) and supplied.get("values"):
                        await deps.store.set_credentials(user_id, app, supplied["values"])
                        credentials = supplied["values"]
                    else:
                        temp = {"messages": messages}
                        answer_call(temp, call, "Not run: credentials were not supplied.")
                        return {"step_count": step, "active_role": role, "next_role": role, "messages": temp["messages"]}

            events.append({"type": "tool_call", "app": app, "tool": tool, "arguments": redact_dict(arguments)})
            t0 = time.monotonic()
            is_error, text = await conn.call(
                tool, arguments, credentials, agent_role=role, task_id=task_id
            )
            dur_ms = int((time.monotonic() - t0) * 1000)
            try:
                await deps.store.log_tool_call(
                    user_id=user_id,
                    session_id=session_id,
                    task_id=task_id,
                    agent_role=role,
                    app=app,
                    tool=tool,
                    arguments=arguments,
                    ok=not is_error,
                    duration_ms=dur_ms,
                    trace_id=current_trace_id(),
                    error_excerpt=text if is_error else None,
                )
            except Exception as exc:
                log.warning("Failed to record tool_audit_logs: %s", type(exc).__name__)

            if is_error and AUTH_FAILED_MARKER in text and conn.needs_auth(tool):
                await deps.store.delete_credentials(user_id, app)
                supplied = interrupt({
                    "type": "credentials_required",
                    "app": app,
                    "fields": conn.config.auth_fields,
                    "help": conn.config.auth_help,
                    "error": "Sign-in failed. Check your details and try again.",
                })
                if isinstance(supplied, dict) and supplied.get("values"):
                    await deps.store.set_credentials(user_id, app, supplied["values"])
                return {"step_count": step, "active_role": role, "next_role": role, "messages": messages}

            clipped = text[:MAX_TOOL_RESULT_CHARS] or ("Error" if is_error else "Done")
            temp = {"messages": messages}
            answer_call(temp, call, f"Error: {clipped}" if is_error else clipped)
            events.append({"type": "tool_result", "app": app, "tool": tool, "ok": not is_error})
            return {
                "step_count": step,
                "active_role": role,
                "next_role": role,
                "messages": temp["messages"],
                "approved_call_ids": approved_ids,
                "pending_action": None,
                "events": events,
            }

        # 2. No unanswered tool call -> invoke role-scoped LLM once.
        sys_parts = [ROLE_PROMPTS[role]]
        if state.get("memory_context"):
            sys_parts.append(state["memory_context"])
        if state.get("task_goal"):
            sys_parts.append(f"Current task goal: {state['task_goal']}")
        tools = _tools_for_role(deps.hub, role)
        max_tokens = 220 if role == "voice_concierge" else 1200

        # Final safety clamp so prompt + history never breaches context floor.
        sys_text = "\n\n".join(sys_parts)
        if estimate_tokens(sys_text) > 6500:
            sys_text, _ = truncate_to_tokens(sys_text, 6500)

        llm_res = await deps.llm.chat_routed(
            [{"role": "system", "content": sys_text}, *messages],
            tools,
            session_id,
            role=role,
            max_tokens=max_tokens,
        )
        msg = dict(llm_res.message)
        calls = msg.get("tool_calls") or []
        if calls:
            for c in calls:
                c["id"] = c.get("id") or f"call_{uuid.uuid4().hex}"
            msg["tool_calls"] = calls
            messages.append(msg)
            return {
                "step_count": step,
                "active_role": role,
                "next_role": role,
                "messages": messages,
                "last_model_routed": llm_res.routed_via or llm_res.model_requested,
            }

        reply_text = (msg.get("content") or "").strip() or "I could not produce an answer."
        msg["content"] = reply_text
        messages.append(msg)

        updates: dict[str, Any] = {
            "step_count": step,
            "active_role": role,
            "messages": messages,
            "final_reply": reply_text,
            "handoff_note": f"{role}: {reply_text[:400]}",
            "last_model_routed": llm_res.routed_via or llm_res.model_requested,
        }
        if role == "voice_concierge":
            updates["next_role"] = "done"
        elif role == "coder":
            updates["next_role"] = "qa_reviewer"
        elif role == "qa_reviewer":
            if "QA_FAIL" in reply_text.upper():
                bounces = int(state.get("qa_bounces", 0)) + 1
                updates["qa_bounces"] = bounces
                updates["next_role"] = "pm_supervisor" if bounces > getattr(deps.settings, "max_qa_bounces", 2) else "coder"
            else:
                updates["next_role"] = "pm_supervisor"
        else:
            updates["next_role"] = "pm_supervisor"
        return updates

    return worker_node
