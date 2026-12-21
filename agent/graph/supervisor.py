"""PM / Supervisor routing logic, strict JSON parser, and callback escalation with dedupe."""
from __future__ import annotations

import json
import re
from typing import Any

from ..observability import start_span

VALID_TARGETS = frozenset({"voice_concierge", "ceo", "architect", "coder", "devops_deployer", "qa_reviewer", "done", "blocked"})
VALID_URGENCIES = frozenset({"none", "normal", "high", "critical"})
CALLBACK_DEDUPE_TTL_SEC = 300

SUPERVISOR_PROMPT = """You are the Engineering Manager of an autonomous AI software company.
Coordinate the specialist team using compact requirement briefs (higher-context -> lower-context):
- architect: designs specs, inspects repo/DB read-only, writes decisions to shared memory.
- coder: edits code inside workspaces/<repo_slug> on a feature branch, runs builds/tests, commits, pushes feat/* & opens PR on private AI repos.
- devops_deployer: hosts verified apps on loopback 127.0.0.1:18000-18099 via preview_host (static preferred) and probes HTTP health.
- qa_reviewer: inspects diffs, runs tests, verifies hosted preview HTTP health, concludes QA_PASS or QA_FAIL.
- ceo: receives final completed evidence bundle for sign-off (or escalated scope doubts).
- voice_concierge: gives concise spoken updates to the owner.

Respond ONLY with a single JSON object (no markdown fences):
{
  "next": "architect" | "coder" | "devops_deployer" | "qa_reviewer" | "ceo" | "voice_concierge" | "done" | "blocked",
  "brief": "compact requirement brief for the next specialist (only what they need)",
  "reply": "brief message for the user (required if done or blocked)",
  "reason": "short routing rationale",
  "callback_urgency": "none" | "normal" | "high" | "critical"
}

Rules:
- Never claim work is done unless tool results, preview health (if requested), and qa_reviewer confirm it.
- Preferred pipeline for app builds: architect -> coder -> devops_deployer -> qa_reviewer -> ceo.
- Filesystem paths are relative to the workspace root (e.g. '<repo_slug>/index.html', NEVER 'workspaces/').
- If needs_preview is true and evidence has no preview_url, route to devops_deployer (never ceo).
- If a child task is already done with evidence, advance to the next stage; send "ceo" once QA_PASS is confirmed.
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
            "brief": "",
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
        "brief": str(obj.get("brief") or "").strip()[:700],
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
    preview_url: str = "",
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
        "preview_url": preview_url or "",
    }
    await deps.hot_state.enqueue_callback(payload)
    return True


def make_supervisor_node(deps):
    async def pm_supervisor_node(state: dict[str, Any]) -> dict[str, Any]:
        import time

        step = int(state.get("step_count", 0)) + 1
        llm_calls = int(state.get("llm_call_count", 0))
        max_steps = int(state.get("max_steps", deps.settings.max_graph_steps))
        max_llm = int(getattr(deps.settings, "max_task_llm_calls", 60))
        timeout_sec = int(getattr(deps.settings, "task_timeout_sec", 900))
        started_ts = float(state.get("started_at_ts") or 0.0)
        task_id = state.get("active_task_id")
        user_id = state["user_id"]
        evidence = dict(state.get("evidence") or {})

        if step > max_steps or llm_calls > max_llm or (started_ts > 0 and (time.monotonic() - started_ts) > timeout_sec):
            reason = "Reached max orchestration steps, LLM budget, or task timeout."
            return {
                "step_count": step,
                "active_role": "pm_supervisor",
                "next_role": "blocked",
                "stage": "blocked",
                "final_reply": f"Paused: {reason}",
                "callback_event": {"reason": "blocker", "urgency": "normal", "summary": reason},
            }

        qa_bounces = int(state.get("qa_bounces", 0))
        max_bounces = int(getattr(deps.settings, "max_qa_bounces", 2))
        if qa_bounces > max_bounces:
            return {
                "step_count": step,
                "active_role": "pm_supervisor",
                "next_role": "blocked",
                "stage": "blocked",
                "final_reply": f"Blocked: QA failed after {max_bounces} revision cycles. Owner input needed.",
                "callback_event": {
                    "reason": "blocker",
                    "urgency": "high",
                    "summary": f"Task blocked after {max_bounces} QA bounces.",
                },
            }

        # Tier 1 internal escalation handler (Dev/QA/DevOps -> Manager -> optional CEO escalation).
        esc_id = state.get("pending_escalation_id")
        if esc_id and state.get("stage") == "escalation_manager":
            rounds = int(state.get("escalation_rounds", 0)) + 1
            max_rounds = int(getattr(deps.settings, "max_escalation_rounds", 2))
            question = state.get("handoff_note") or "Worker requested manager review."
            if rounds > max_rounds:
                if hasattr(deps.store, "resolve_escalation"):
                    await deps.store.resolve_escalation(
                        esc_id, decision="escalated", resolution=f"Forwarded to CEO after {rounds} rounds.", user_id=user_id
                    )
                new_esc = None
                if hasattr(deps.store, "create_escalation"):
                    new_esc = await deps.store.create_escalation(
                        user_id=user_id, task_id=task_id, from_role="pm_supervisor", to_role="ceo",
                        kind="scope", question=question, round_num=rounds, evidence_json=evidence,
                    )
                return {
                    "step_count": step, "active_role": "pm_supervisor", "next_role": "ceo",
                    "stage": "escalation_ceo", "escalation_rounds": rounds, "pending_escalation_id": new_esc,
                    "handoff_note": question,
                }
            res_esc = await deps.llm.chat_routed(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are the Engineering Manager handling a worker escalation ticket. "
                            "Approve safe sandboxed work inside workspaces/ (static/loopback previews, feature branches, private AI repos). "
                            "Escalate to CEO ONLY if scope/requirements are genuinely ambiguous or outside sandbox. "
                            "Reply ONLY JSON: {\"decision\":\"approved|answered|rejected|escalate_ceo\",\"resolution\":\"short instruction\",\"resume_role\":\"coder|architect|devops_deployer|qa_reviewer\"}"
                        ),
                    },
                    {"role": "user", "content": f"Goal: {state.get('task_goal','')}\nBrief: {state.get('requirement_brief','')}\nTicket: {question}"},
                ],
                tools=[], session_id=state["session_id"], role="pm_supervisor", max_tokens=250,
            )
            esc_obj = parse_supervisor_decision(res_esc.message.get("content") or "")
            raw_txt = (res_esc.message.get("content") or "").strip()
            try:
                raw_json = json.loads(_FENCE_RE.sub("", raw_txt).strip())
            except ValueError:
                raw_json = {}
            dec = str(raw_json.get("decision", "approved")).lower()
            resolution = str(raw_json.get("resolution") or esc_obj.get("reason") or "Proceed cleanly.").strip()[:600]
            resume_role = str(raw_json.get("resume_role") or "coder").strip().lower()
            if resume_role not in ("architect", "coder", "devops_deployer", "qa_reviewer"):
                resume_role = "coder"
            if dec == "escalate_ceo":
                if hasattr(deps.store, "resolve_escalation"):
                    await deps.store.resolve_escalation(esc_id, decision="escalated", resolution=resolution, user_id=user_id)
                new_esc = None
                if hasattr(deps.store, "create_escalation"):
                    new_esc = await deps.store.create_escalation(
                        user_id=user_id, task_id=task_id, from_role="pm_supervisor", to_role="ceo",
                        kind="scope", question=f"{question} | Manager note: {resolution}", round_num=rounds, evidence_json=evidence,
                    )
                return {
                    "step_count": step, "llm_call_count": llm_calls + 1, "active_role": "pm_supervisor",
                    "next_role": "ceo", "stage": "escalation_ceo", "escalation_rounds": rounds,
                    "pending_escalation_id": new_esc, "handoff_note": f"{question} | {resolution}",
                }
            if hasattr(deps.store, "resolve_escalation"):
                await deps.store.resolve_escalation(esc_id, decision=dec if dec in ("approved", "answered", "rejected") else "answered", resolution=resolution, user_id=user_id)
            return {
                "step_count": step, "llm_call_count": llm_calls + 1, "active_role": "pm_supervisor",
                "next_role": resume_role, "pending_escalation_id": None, "escalation_rounds": rounds,
                "requirement_brief": f"{state.get('requirement_brief','')}\nManager decision: {resolution}".strip()[:900],
                "handoff_note": f"Manager ({dec}): {resolution}",
            }

        # Auto-merge PR on brand-new private AI repos right after QA_PASS (IT-team policy).
        if (
            str(evidence.get("qa_verdict") or "").upper() == "QA_PASS"
            and state.get("is_ai_repo")
            and evidence.get("github_pr_number")
            and evidence.get("github_owner")
            and evidence.get("github_repo")
            and not evidence.get("github_merged")
            and "git" in deps.hub.apps
        ):
            creds = await deps.store.get_credentials(user_id, "git") if hasattr(deps.store, "get_credentials") else None
            if creds:
                ok_err, txt = await deps.hub.apps["git"].call(
                    "merge_pull_request",
                    {
                        "owner": evidence["github_owner"],
                        "repo": evidence["github_repo"],
                        "pull_number": int(evidence["github_pr_number"]),
                    },
                    creds,
                    agent_role="pm_supervisor",
                    task_id=task_id,
                )
                if not ok_err:
                    evidence["github_merged"] = True
                    if task_id and hasattr(deps.store, "add_task_event"):
                        await deps.store.add_task_event(
                            task_id, "github_pr_merged", "pm_supervisor",
                            {"pr_number": evidence["github_pr_number"], "repo": evidence["github_repo"]},
                            trace_id=state.get("trace_id"),
                        )
                    if task_id and hasattr(deps.store, "update_task_status"):
                        await deps.store.update_task_status(task_id, "running", evidence_patch={"github_merged": True})

        # Deterministic CEO handoff when QA passed on a CEO-planned Work Order.
        if state.get("work_order") and str(evidence.get("qa_verdict") or "").upper() == "QA_PASS":
            return {
                "step_count": step,
                "active_role": "pm_supervisor",
                "next_role": "ceo",
                "stage": "ceo_review",
                "evidence": evidence,
                "handoff_note": "QA_PASS verified with evidence; submitting to CEO for final sign-off.",
            }

        # Use auto:smart for active task planning; auto:fast for quick routing/dispatch.
        llm_role = "pm_supervisor" if state.get("channel") == "task_queue" else "dispatch"
        mem = state.get("memory_context", "")
        handoff = state.get("handoff_note", "")
        work_order = state.get("work_order") or {}
        recent = "\n".join(
            f"{m.get('role')}: {str(m.get('content') or '')[:400]}"
            for m in (state.get("messages") or [])[-6:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        )
        prompt_parts = [SUPERVISOR_PROMPT]
        if mem:
            prompt_parts.append(f"Shared context:\n{mem}")
        if state.get("task_goal"):
            prompt_parts.append(f"Active task goal: {state['task_goal']}")
        if work_order:
            prompt_parts.append(f"CEO Work Order: {json.dumps(work_order)[:900]}")
        if evidence:
            prompt_parts.append(f"Current Evidence: {json.dumps(evidence)[:800]}")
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

        # Keep backwards compatibility: if no work_order, allow "done" directly;
        # if work_order exists, enforce pipeline order (never send CEO empty evidence).
        target = decision["next"]
        if work_order and target in ("done", "ceo") and not evidence.get("qa_verdict"):
            target = "coder" if not evidence.get("build_ok") and not evidence.get("preview_url") else "qa_reviewer"
        stage_map = {
            "architect": "architecture",
            "coder": "coding",
            "devops_deployer": "deploying",
            "qa_reviewer": "qa",
            "ceo": "ceo_review",
            "done": "done",
            "blocked": "blocked",
        }
        next_stage = stage_map.get(target, state.get("stage") or "planning")
        if task_id and target in ("architect", "coder", "devops_deployer", "qa_reviewer", "ceo") and hasattr(deps.store, "update_task_status"):
            await deps.store.update_task_status(task_id, "running", owner_role=target, stage=next_stage)

        updates: dict[str, Any] = {
            "step_count": step,
            "llm_call_count": llm_calls + 1,
            "active_role": "pm_supervisor",
            "next_role": target,
            "stage": next_stage,
            "evidence": evidence,
            "handoff_note": decision["reason"],
            "last_model_routed": res.routed_via or res.model_requested,
        }
        if decision.get("brief"):
            updates["requirement_brief"] = decision["brief"]
        if target in ("done", "blocked"):
            updates["final_reply"] = decision["reply"] or state.get("final_reply") or "Done."
            if decision["callback_urgency"] != "none" or target == "blocked":
                cb_reason = "blocker" if target == "blocked" else "task_completed"
                cb_urgency = decision["callback_urgency"] if decision["callback_urgency"] != "none" else "normal"
                updates["callback_event"] = {
                    "reason": cb_reason,
                    "urgency": cb_urgency,
                    "summary": updates["final_reply"][:280],
                }
                await emit_callback_with_dedupe(
                    deps,
                    user_id=user_id,
                    task_id=task_id,
                    reason=cb_reason,
                    urgency=cb_urgency,
                    summary=updates["final_reply"],
                    preview_url=evidence.get("preview_url") or "",
                )
        return updates

    return pm_supervisor_node
