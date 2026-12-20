"""PM / Supervisor routing logic, strict JSON parser, and callback escalation with dedupe."""
from __future__ import annotations

import json
import re
from typing import Any

from ..observability import start_span

VALID_TARGETS = frozenset({"voice_concierge", "architect", "coder", "qa_reviewer", "done", "blocked"})
VALID_URGENCIES = frozenset({"none", "normal", "high", "critical"})
CALLBACK_DEDUPE_TTL_SEC = 300

SUPERVISOR_PROMPT = """You are the PM / Engineering Supervisor of an autonomous AI software company.
Coordinate the specialist team:
- architect: designs specs, inspects repo/DB read-only, writes decisions to shared memory.
- coder: edits code inside workspaces/<repo>, runs builds/tests, creates local commits.
- qa_reviewer: inspects diffs and runs tests to verify acceptance criteria.
- voice_concierge: gives concise spoken updates to the owner.

Respond ONLY with a single JSON object (no markdown fences):
{
  "next": "architect" | "coder" | "qa_reviewer" | "voice_concierge" | "done" | "blocked",
  "reply": "brief message for the user (required if done or blocked)",
  "reason": "short routing rationale",
  "callback_urgency": "none" | "normal" | "high" | "critical"
}

Rules:
- Never claim work is done unless tool results or qa_reviewer confirm it.
- Prefer architect -> coder -> qa_reviewer -> done for non-trivial code changes.
- If QA failed more than twice or credentials/decisions are missing, return next="blocked".
"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_supervisor_decision(raw_text: str) -> dict[str, str]:
    """Parse strict JSON routing output safely, falling back to done without crashing."""
    text = (raw_text or "").strip()
    cleaned = _FENCE_RE.sub("", text).strip()
    obj: dict[str, Any] | None = None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            obj = parsed
    except ValueError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    obj = parsed
            except ValueError:
                obj = None

    if obj is None:
        return {
            "next": "done",
            "reply": text or "Task update complete.",
            "reason": "fallback_non_json",
            "callback_urgency": "none",
        }

    target = str(obj.get("next", "done")).strip().lower()
    if target not in VALID_TARGETS:
        target = "done"
    urgency = str(obj.get("callback_urgency", "none")).strip().lower()
    if urgency not in VALID_URGENCIES:
        urgency = "none"
    return {
        "next": target,
        "reply": str(obj.get("reply") or "").strip(),
        "reason": str(obj.get("reason") or "").strip()[:300],
        "callback_urgency": urgency,
    }


async def emit_callback_with_dedupe(
    deps,
    *,
    user_id: str,
    task_id: str | None,
    reason: str,
    urgency: str,
    summary: str,
    approval_id: str | None = None,
) -> bool:
    """Enqueue an outbound call event into Redis callbacks:outbound with 5-min dedupe cooldown."""
    if deps.hot_state is None:
        return False
    dedupe_key = f"cb:dedupe:{task_id or user_id}:{reason}"
    if urgency != "critical":
        acquired = await deps.hot_state.client.set(dedupe_key, "1", nx=True, ex=CALLBACK_DEDUPE_TTL_SEC)
        if not acquired:
            return False
    payload = {
        "user_id": user_id,
        "task_id": task_id or "",
        "reason": reason,
        "urgency": urgency,
        "summary": summary[:280],
        "approval_id": approval_id or "",
    }
    await deps.hot_state.enqueue_callback(payload)
    return True


def make_supervisor_node(deps):
    async def pm_supervisor_node(state: dict[str, Any]) -> dict[str, Any]:
        step = int(state.get("step_count", 0)) + 1
        max_steps = int(state.get("max_steps", deps.settings.max_graph_steps))
        if step > max_steps:
            return {
                "step_count": step,
                "active_role": "pm_supervisor",
                "next_role": "blocked",
                "final_reply": "Paused: reached max orchestration steps for this run.",
                "callback_event": {
                    "reason": "blocker",
                    "urgency": "normal",
                    "summary": "Reached max orchestration steps; review task status.",
                },
            }

        qa_bounces = int(state.get("qa_bounces", 0))
        max_bounces = int(getattr(deps.settings, "max_qa_bounces", 2))
        if qa_bounces > max_bounces:
            return {
                "step_count": step,
                "active_role": "pm_supervisor",
                "next_role": "blocked",
                "final_reply": f"Blocked: QA failed after {max_bounces} revision cycles. Owner input needed.",
                "callback_event": {
                    "reason": "blocker",
                    "urgency": "high",
                    "summary": f"Task blocked after {max_bounces} QA bounces.",
                },
            }

        # Use auto:smart for active task planning; auto:fast for quick routing/dispatch.
        llm_role = "pm_supervisor" if state.get("channel") == "task_queue" else "dispatch"
        mem = state.get("memory_context", "")
        handoff = state.get("handoff_note", "")
        recent = "\n".join(
            f"{m.get('role')}: {str(m.get('content') or '')[:500]}"
            for m in (state.get("messages") or [])[-8:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        )
        prompt_parts = [SUPERVISOR_PROMPT]
        if mem:
            prompt_parts.append(f"Shared context:\n{mem}")
        if state.get("task_goal"):
            prompt_parts.append(f"Active task goal: {state['task_goal']}")
        if handoff:
            prompt_parts.append(f"Latest worker handoff: {handoff}")

        with start_span(
            "orchestrator.route",
            {"agent.role": "pm_supervisor", "llm.dispatch_role": llm_role, "orchestrator.step": step},
        ) as span:
            res = await deps.llm.chat_routed(
                [
                    {"role": "system", "content": "\n\n".join(prompt_parts)},
                    {"role": "user", "content": recent or state.get("task_goal") or "Determine next step."},
                ],
                tools=[],
                session_id=state["session_id"],
                role=llm_role,
                max_tokens=300,
            )
            decision = parse_supervisor_decision(res.message.get("content") or "")
            span.set_attribute("orchestrator.next", decision["next"])
            span.set_attribute("llm.routed_via", res.routed_via or res.model_requested)

        updates: dict[str, Any] = {
            "step_count": step,
            "active_role": "pm_supervisor",
            "next_role": decision["next"],
            "handoff_note": decision["reason"],
            "last_model_routed": res.routed_via or res.model_requested,
        }
        if decision["next"] in ("done", "blocked"):
            updates["final_reply"] = decision["reply"] or state.get("final_reply") or "Done."
            if decision["callback_urgency"] != "none" or decision["next"] == "blocked":
                cb_reason = "blocker" if decision["next"] == "blocked" else "task_completed"
                cb_urgency = decision["callback_urgency"] if decision["callback_urgency"] != "none" else "normal"
                updates["callback_event"] = {
                    "reason": cb_reason,
                    "urgency": cb_urgency,
                    "summary": updates["final_reply"][:280],
                }
                await emit_callback_with_dedupe(
                    deps,
                    user_id=state["user_id"],
                    task_id=state.get("active_task_id"),
                    reason=cb_reason,
                    urgency=cb_urgency,
                    summary=updates["final_reply"],
                )
        return updates

    return pm_supervisor_node
