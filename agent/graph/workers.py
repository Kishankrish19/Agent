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
from ..reports import record_work_report
from .pipeline import run_coder_fast_path, run_devops_deterministic, run_qa_deterministic_and_review
from .supervisor import emit_callback_with_dedupe

log = logging.getLogger("agent.graph.workers")

ROLE_PROMPTS: dict[str, str] = {
    "voice_concierge": (
        "You are the concise English-only voice concierge for an autonomous AI software company. "
        "Keep answers short, natural, spoken-friendly (1-3 sentences, no markdown code blocks or XML tags). "
        "You can check tasks, pause/resume/cancel tasks, or enqueue engineering tasks. "
        "If the user asks for actual code edits, design, debugging, or review, call handoff_to_supervisor."
    ),
    "architect": (
        "You are the Principal Architect. Produce a concise technical spec and acceptance criteria in ONE turn "
        "(do not inspect nonexistent repos). Workspace paths are relative to the workspace root (never prefix with 'workspaces/'). "
        "Never claim changes were coded unless coder executes them."
    ),
    "coder": (
        "You are the Senior Software Engineer. Implement complete, working code inside '<repo_slug>/' using RELATIVE paths "
        "(e.g. '<repo_slug>/index.html' — NEVER prefix paths with 'workspaces/'). "
        "For single-file HTML/CSS/JS apps, write the FULL, COMPLETE file in ONE fs.write_file call first (never truncate or use placeholders). "
        "Then run git.init_repo(repo='<repo_slug>'), git.create_branch(repo='<repo_slug>', branch='feat/...'), and git.commit_changes. "
        "Do NOT call GitHub repo/push/PR tools unless GitHub credentials were explicitly requested/saved. "
        "Do NOT waste steps calling list_dir on '.' or 'workspaces'. Never emit XML <tool_call> tags as text; use native tool calling only."
    ),
    "devops_deployer": (
        "You are the DevOps & Preview Engineer. Do NOT write or edit source code and do NOT emit XML <tool_call> tags. "
        "Use native tool calling ONLY: call preview.deploy_static(slug='<repo_slug>', repo='<repo_slug>') for static HTML/CSS/JS apps "
        "(or preview.deploy_process for server apps), then call preview.health_check(slug='<repo_slug>'). "
        "Finish by reporting the exact live URL, mode, port, and HTTP status."
    ),
    "qa_reviewer": (
        "You are the QA & Code Reviewer. You have NO shell tool — NEVER emit <tool_call> XML tags as text. "
        "Use RELATIVE paths (e.g. '<repo_slug>/index.html', NEVER 'workspaces/...') with fs.read_file to verify the code is complete "
        "(no truncation, valid closing </html>, meets acceptance criteria), and call preview.health_check(slug='<repo_slug>') if a preview is required. "
        "Conclude strictly with QA_PASS if code is complete AND preview health passed (when required), otherwise QA_FAIL: <concise reason>."
    ),
}

ROLE_MAX_TOOL_CALLS: dict[str, int] = {
    "architect": 3,
    "coder": 12,
    "devops_deployer": 6,
    "qa_reviewer": 6,
}

# Least-privilege MCP tool allowlists per role (enforces IT-team separation of duties).
ROLE_TOOL_ALLOWLIST: dict[str, dict[str, list[str]]] = {
    "voice_concierge": {},
    "architect": {
        "fs": ["list_dir", "read_file", "search_text"],
        "git": ["git_status", "git_diff", "git_log"],
        "pg": ["list_tables", "describe_table", "query_readonly"],
    },
    "coder": {
        "fs": ["*"],
        "git": [
            "init_repo", "git_status", "git_diff", "git_log",
            "create_branch", "commit_changes", "create_github_repo",
            "set_github_remote", "push_branch", "create_pull_request",
        ],
        "build": ["run_allowlisted", "run_custom_command"],
    },
    "devops_deployer": {
        "fs": ["list_dir", "read_file"],
        "preview": ["allocate_port", "deploy_static", "deploy_process", "health_check", "list_previews", "stop_preview"],
    },
    "qa_reviewer": {
        "fs": ["list_dir", "read_file", "search_text"],
        "git": ["git_status", "git_diff", "git_log", "get_pull_request", "list_pull_requests"],
        "pg": ["list_tables", "describe_table", "query_readonly"],
        "build": ["run_allowlisted"],
        "preview": ["health_check", "list_previews"],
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

SYNTHETIC_ESCALATION_TOOL: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "escalate_to_manager",
            "description": "Escalate a doubt, design question, or routine approval up to the Engineering Manager.",
            "parameters": {
                "type": "object",
                "required": ["question"],
                "properties": {
                    "kind": {"type": "string", "enum": ["doubt", "approval", "scope", "blocker"]},
                    "question": {"type": "string"},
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
        tools = [*tools, *SYNTHETIC_ARCHITECT_TOOLS, *SYNTHETIC_ESCALATION_TOOL]
    elif role in ("coder", "devops_deployer", "qa_reviewer"):
        tools = [*tools, *SYNTHETIC_ESCALATION_TOOL]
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

    if name == "escalate_to_manager":
        question = str(arguments.get("question") or "").strip()[:1200]
        kind = str(arguments.get("kind") or "doubt").strip()
        if not question:
            return True, "question is required", extra_updates
        esc_id = None
        if hasattr(deps.store, "create_escalation"):
            esc_id = await deps.store.create_escalation(
                user_id=user_id,
                task_id=state.get("active_task_id"),
                from_role=state.get("active_role", "coder"),
                to_role="pm_supervisor",
                kind=kind if kind in ("doubt", "approval", "scope", "blocker") else "doubt",
                question=question,
                round_num=int(state.get("escalation_rounds", 0)) + 1,
                evidence_json=state.get("evidence") or {},
            )
        extra_updates["pending_escalation_id"] = esc_id
        extra_updates["stage"] = "escalation_manager"
        extra_updates["next_role"] = "pm_supervisor"
        extra_updates["handoff_note"] = f"{state.get('active_role','worker')} escalated ({kind}): {question}"
        return False, json.dumps({"ok": True, "escalation_id": esc_id, "routed_to": "pm_supervisor"}), extra_updates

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
            msg_blk = "Stopped: reached maximum orchestration steps."
            if task_id and hasattr(deps.store, "update_task_status"):
                await deps.store.update_task_status(
                    task_id, "blocked", owner_role=role, stage="blocked", blocker_reason=msg_blk
                )
            await emit_callback_with_dedupe(
                deps, user_id=user_id, task_id=task_id, reason="blocker", urgency="high",
                summary=f"Task paused in {role}: {msg_blk}",
            )
            return {
                "step_count": step,
                "active_role": role,
                "next_role": "blocked",
                "stage": "blocked",
                "final_reply": msg_blk,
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

            if fname in {"list_active_tasks", "enqueue_task", "task_control", "handoff_to_supervisor", "write_decision", "escalate_to_manager"}:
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

            # Tier 1 internal auto-approval for private AI-created repo PR flow; Tier 2 Boss gate for everything destructive.
            tier1_ai_git = (
                app == "git"
                and state.get("is_ai_repo")
                and tool in ("create_github_repo", "push_branch", "create_pull_request")
                and (tool != "create_github_repo" or arguments.get("private", True) is not False)
            )
            if conn.needs_confirmation(tool) and not tier1_ai_git and call_id not in approved_ids:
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
            role_calls = dict(state.get("role_tool_calls") or {})
            role_calls[role] = int(role_calls.get(role, 0)) + 1
            evidence = dict(state.get("evidence") or {})
            if not is_error:
                try:
                    parsed_res = json.loads(clipped)
                    if isinstance(parsed_res, dict):
                        if app == "preview" and tool in ("deploy_static", "deploy_process") and parsed_res.get("url"):
                            evidence["preview_url"] = parsed_res["url"]
                            evidence["preview_slug"] = parsed_res.get("slug", "")
                            evidence["preview_port"] = parsed_res.get("port")
                            evidence["preview_mode"] = parsed_res.get("mode", "")
                        elif app == "preview" and tool == "health_check":
                            evidence["http_status"] = parsed_res.get("http_status")
                            evidence["preview_healthy"] = bool(parsed_res.get("ok"))
                        elif app == "git" and tool == "create_github_repo" and parsed_res.get("html_url"):
                            evidence["github_url"] = parsed_res["html_url"]
                            evidence["github_owner"] = parsed_res.get("owner", "")
                            evidence["github_repo"] = parsed_res.get("name", "")
                        elif app == "git" and tool == "create_pull_request" and parsed_res.get("html_url"):
                            evidence["github_pr_url"] = parsed_res["html_url"]
                            evidence["github_pr_number"] = parsed_res.get("number")
                        elif app == "build" and tool == "run_allowlisted":
                            evidence["build_ok"] = bool(parsed_res.get("ok"))
                except (ValueError, TypeError):
                    pass
                if evidence != (state.get("evidence") or {}) and task_id and hasattr(deps.store, "update_task_status"):
                    await deps.store.update_task_status(task_id, "running", evidence_patch=evidence)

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
                "evidence": evidence,
                "role_tool_calls": role_calls,
                "events": events,
            }

        # Fast deterministic LangGraph pipeline for structured Work Orders (avoids fragile ReAct loops).
        if not pending and state.get("work_order"):
            if role == "coder":
                fast_out = await run_coder_fast_path(deps, state)
                if fast_out is not None:
                    return fast_out
            elif role == "devops_deployer":
                fast_out = await run_devops_deterministic(deps, state)
                if fast_out is not None:
                    return fast_out
            elif role == "qa_reviewer":
                fast_out = await run_qa_deterministic_and_review(deps, state)
                if fast_out is not None:
                    return fast_out

        # 2. No unanswered tool call -> invoke role-scoped LLM once with compact higher->lower brief.
        role_calls = dict(state.get("role_tool_calls") or {})
        used_calls = int(role_calls.get(role, 0))
        max_role_calls = ROLE_MAX_TOOL_CALLS.get(role)
        repo_slug = (state.get("repo_slug") or state.get("project_key") or "").strip()
        repo_exists = False
        if repo_slug and repo_slug != "global":
            try:
                ws_root = deps.settings.workspaces_root.resolve()
                repo_exists = (ws_root / repo_slug).resolve().is_dir()
            except Exception:
                repo_exists = False

        sys_parts = [ROLE_PROMPTS[role]]
        if state.get("boss_instructions"):
            sys_parts.append(f"Boss instructions (highest priority): {state['boss_instructions']}")
        if state.get("requirement_brief"):
            sys_parts.append(f"Requirement brief:\n{state['requirement_brief']}")
        elif state.get("task_goal"):
            sys_parts.append(f"Current task goal: {state['task_goal']}")
        if repo_slug and repo_slug != "global":
            sys_parts.append(f"Target workspace repo slug: {repo_slug} (exists={repo_exists}; use relative fs path '{repo_slug}/...', NEVER 'workspaces/{repo_slug}')")
            if role == "architect" and not repo_exists:
                sys_parts.append(
                    "This is a brand-new project and the folder does not exist yet. "
                    "Do NOT call fs.list_dir or git.git_status to look for it — output your concise technical spec and acceptance criteria directly right now."
                )
            elif role == "devops_deployer":
                sys_parts.append(
                    f"Action required: call preview.deploy_static(slug='{repo_slug}', repo='{repo_slug}') now, then preview.health_check(slug='{repo_slug}')."
                )
            elif role == "qa_reviewer":
                ev_cur = state.get("evidence") or {}
                sys_parts.append(
                    f"Preview status: needs_preview={bool(ev_cur.get('needs_preview'))}, preview_url={ev_cur.get('preview_url') or 'NONE'}."
                )
        if state.get("memory_context"):
            sys_parts.append(state["memory_context"])
        if max_role_calls is not None and used_calls >= max_role_calls:
            sys_parts.append(
                f"You have reached your tool budget ({used_calls}/{max_role_calls}). "
                "Do not call more tools — write your concise handoff summary right now."
            )
            tools = []
        elif role == "architect" and not repo_exists:
            tools = []
        else:
            tools = _tools_for_role(deps.hub, role)
        if role == "voice_concierge":
            max_tokens = 220
        elif role == "coder":
            max_tokens = 4096
        else:
            max_tokens = 1400

        # Final safety clamp so prompt + history never breaches context floor.
        sys_text = "\n\n".join(sys_parts)
        if estimate_tokens(sys_text) > 6500:
            sys_text, _ = truncate_to_tokens(sys_text, 6500)

        llm_calls = int(state.get("llm_call_count", 0)) + 1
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
                "llm_call_count": llm_calls,
                "active_role": role,
                "next_role": role,
                "messages": messages,
                "last_model_routed": llm_res.routed_via or llm_res.model_requested,
            }

        raw_reply = (msg.get("content") or "").strip() or "I could not produce an answer."
        had_xml_tool_leak = ("<tool_call" in raw_reply.lower()) or ("<toolcall" in raw_reply.lower()) or ("<function=" in raw_reply.lower())
        reply_text = raw_reply
        msg["content"] = reply_text
        messages.append(msg)

        evidence = dict(state.get("evidence") or {})
        verdict = "DONE"
        if role == "qa_reviewer":
            needs_prev = bool((state.get("work_order") or {}).get("needs_preview") or evidence.get("needs_preview"))
            if had_xml_tool_leak:
                verdict = "QA_FAIL"
                reply_text = "QA_FAIL: QA reviewer emitted malformed XML tool-call text instead of completing verification."
                msg["content"] = reply_text
            elif needs_prev and not evidence.get("preview_url"):
                verdict = "QA_FAIL"
                reply_text = "QA_FAIL: Live preview was required but preview_url is missing."
                msg["content"] = reply_text
            elif "QA_FAIL" in reply_text.upper():
                verdict = "QA_FAIL"
            elif "QA_PASS" in reply_text.upper():
                verdict = "QA_PASS"
            else:
                verdict = "QA_FAIL"
                reply_text = f"QA_FAIL: QA did not emit explicit QA_PASS. Summary: {reply_text[:300]}"
            evidence["qa_verdict"] = verdict
            if task_id and hasattr(deps.store, "update_task_status"):
                await deps.store.update_task_status(task_id, "running", evidence_patch={"qa_verdict": verdict})

        # Save durable work report (markdown + Postgres + RAG memory) and update child task row.
        child_id = (state.get("child_task_ids") or {}).get(role)
        if role != "voice_concierge":
            await record_work_report(
                deps.store, deps.settings.workspaces_root,
                user_id=user_id, task_id=task_id,
                project_key=state.get("project_key", "global"),
                agent_role=role, stage=state.get("stage", role), verdict=verdict,
                title=f"{role} report: {state.get('task_goal', '')[:80]}",
                summary=reply_text[:1800],
            )
            if child_id and hasattr(deps.store, "update_task_status"):
                await deps.store.update_task_status(
                    child_id, "blocked" if verdict == "QA_FAIL" else "done",
                    owner_role=role, evidence_patch=evidence,
                )

        updates: dict[str, Any] = {
            "step_count": step,
            "llm_call_count": llm_calls,
            "active_role": role,
            "messages": messages,
            "evidence": evidence,
            "final_reply": reply_text,
            "handoff_note": f"{role}: {reply_text[:400]}",
            "last_model_routed": llm_res.routed_via or llm_res.model_requested,
        }
        if role == "voice_concierge":
            updates["next_role"] = "done"
        elif role == "architect" and state.get("work_order"):
            updates["next_role"] = "coder"
            updates["stage"] = "coding"
        elif role == "coder":
            needs_prev = bool((state.get("work_order") or {}).get("needs_preview"))
            updates["next_role"] = "devops_deployer" if (needs_prev and not evidence.get("preview_url")) else "qa_reviewer"
            updates["stage"] = "deploying" if updates["next_role"] == "devops_deployer" else "qa"
        elif role == "devops_deployer":
            updates["next_role"] = "qa_reviewer"
            updates["stage"] = "qa"
        elif role == "qa_reviewer":
            if verdict == "QA_FAIL":
                bounces = int(state.get("qa_bounces", 0)) + 1
                updates["qa_bounces"] = bounces
                needs_prev = bool((state.get("work_order") or {}).get("needs_preview") or evidence.get("needs_preview"))
                retry_target = "devops_deployer" if (needs_prev and not evidence.get("preview_url")) else "coder"
                updates["next_role"] = "pm_supervisor" if bounces > getattr(deps.settings, "max_qa_bounces", 2) else retry_target
                updates["stage"] = ("deploying" if retry_target == "devops_deployer" else "coding") if updates["next_role"] != "pm_supervisor" else "blocked"
            else:
                updates["next_role"] = "pm_supervisor"
        else:
            updates["next_role"] = "pm_supervisor"
        return updates

    return worker_node
