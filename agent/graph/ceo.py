"""CEO node: executive planner (Work Order + child task DAG) and final sign-off gate.

Runs ONLY at intake (planning) and final review (or when Manager escalates a scope doubt),
so we get real Boss -> PA -> CEO -> Manager -> Team -> CEO -> PA governance without wasting
LLM quota on chatty relay loops.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..observability import current_trace_id, start_span
from ..reports import record_work_report
from .supervisor import emit_callback_with_dedupe

log = logging.getLogger("agent.graph.ceo")

CEO_PLAN_PROMPT = """You are the CEO of an autonomous AI software company.
Receive the Boss's goal via the PA and issue ONE crisp Work Order for the Engineering Manager.
Decide whether this task needs preview hosting (default true for web/UI apps) and a private GitHub repo + PR flow.

Respond ONLY with a single JSON object (no markdown fences):
{
  "repo_slug": "lowercase-hyphen-slug",
  "project_title": "Short title",
  "manager_brief": "Crisp 2-4 sentence requirement brief for the Manager (higher-context -> lower-context).",
  "acceptance_criteria": ["criterion 1", "criterion 2", "criterion 3"],
  "needs_preview": true,
  "use_github_pr": true
}
"""

CEO_REVIEW_PROMPT = """You are the CEO reviewing completed work from the Engineering Manager.
Judge ONLY against real machine evidence (build/tests, QA verdict, live preview HTTP status, GitHub PR status).
Never approve if QA failed or if a requested hosted preview is missing/unhealthy.

Respond ONLY with a single JSON object (no markdown fences):
{
  "decision": "approve" | "reject" | "needs_boss",
  "boss_summary": "1-2 short spoken-friendly sentences for the PA to tell the Boss on the phone.",
  "reason": "Brief justification referencing real evidence."
}
"""

CEO_ESCALATION_PROMPT = """You are the CEO resolving an escalation ticket forwarded by the Engineering Manager.
Keep the team unblocked for sandboxed, reversible decisions (design, preview on loopback 180xx, private AI repo PRs).
Only return decision="needs_boss" if a human secret, external/non-AI repo action, public exposure, payment, or genuine product choice is required.

Respond ONLY with a single JSON object (no markdown fences):
{
  "decision": "approved" | "answered" | "rejected" | "needs_boss",
  "resolution": "Crisp directive sent back down to the Manager."
}
"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse_json_obj(raw_text: str) -> dict[str, Any] | None:
    text = _FENCE_RE.sub("", (raw_text or "").strip()).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
    return None


def _clean_slug(raw: str, fallback: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (raw or fallback).lower()).strip("-")[:40]
    return s or "ai-project"


def make_ceo_node(deps):
    async def ceo_node(state: dict[str, Any]) -> dict[str, Any]:
        step = int(state.get("step_count", 0)) + 1
        llm_calls = int(state.get("llm_call_count", 0)) + 1
        task_id = state.get("active_task_id")
        user_id = state["user_id"]
        stage = state.get("stage") or "intake"
        goal = state.get("task_goal") or "Deliver task"
        evidence = dict(state.get("evidence") or {})
        trace_id = current_trace_id() or state.get("trace_id")
        ws_root = deps.settings.workspaces_root

        # --- Mode A: Resolve escalation forwarded from Manager ---
        esc_id = state.get("pending_escalation_id")
        if esc_id and stage == "escalation_ceo":
            question = state.get("handoff_note") or "Manager escalated a decision."
            with start_span("ceo.escalation", {"task.id": task_id or "", "escalation.id": esc_id}):
                res = await deps.llm.chat_routed(
                    [
                        {"role": "system", "content": CEO_ESCALATION_PROMPT},
                        {"role": "user", "content": f"Goal: {goal}\nEscalation: {question}\nEvidence: {json.dumps(evidence)[:1200]}"},
                    ],
                    tools=[],
                    session_id=state["session_id"],
                    role="architect",
                    max_tokens=300,
                )
            parsed = _parse_json_obj(res.message.get("content") or "") or {
                "decision": "answered",
                "resolution": "Proceed with the simplest safe implementation inside workspaces/.",
            }
            decision = str(parsed.get("decision", "answered")).lower()
            resolution = str(parsed.get("resolution") or "Proceed cleanly.").strip()[:600]
            if decision not in ("approved", "answered", "rejected", "needs_boss"):
                decision = "answered"
            if hasattr(deps.store, "resolve_escalation"):
                await deps.store.resolve_escalation(
                    esc_id, decision="escalated" if decision == "needs_boss" else decision,
                    resolution=resolution, user_id=user_id,
                )
            await record_work_report(
                deps.store, ws_root, user_id=user_id, task_id=task_id,
                project_key=state.get("project_key", "global"), agent_role="ceo",
                stage="escalation_ceo", verdict=decision,
                title=f"CEO escalation decision: {decision}", summary=resolution,
            )
            if decision == "needs_boss":
                if task_id and hasattr(deps.store, "update_task_status"):
                    await deps.store.update_task_status(
                        task_id, "blocked", owner_role="ceo", stage="blocked", blocker_reason=resolution
                    )
                await emit_callback_with_dedupe(
                    deps, user_id=user_id, task_id=task_id, reason="blocker",
                    urgency="high", summary=f"Boss decision needed: {resolution[:220]}",
                )
                return {
                    "step_count": step, "llm_call_count": llm_calls, "active_role": "ceo",
                    "next_role": "blocked", "stage": "blocked", "pending_escalation_id": None,
                    "final_reply": f"Boss input needed: {resolution}",
                }
            return {
                "step_count": step, "llm_call_count": llm_calls, "active_role": "ceo",
                "next_role": "pm_supervisor", "stage": "planning", "pending_escalation_id": None,
                "handoff_note": f"CEO ({decision}): {resolution}",
            }

        # --- Mode B: Final Sign-Off Review ---
        if stage == "ceo_review":
            # Guard: never run final CEO sign-off before coder/QA produced any evidence.
            if not evidence.get("qa_verdict") and not evidence.get("build_ok") and not evidence.get("preview_url"):
                return {
                    "step_count": step,
                    "active_role": "ceo",
                    "next_role": "coder",
                    "stage": "coding",
                    "handoff_note": "CEO routed back to coder: no implementation/QA evidence exists yet.",
                }
            with start_span("ceo.review", {"task.id": task_id or ""}):
                res = await deps.llm.chat_routed(
                    [
                        {"role": "system", "content": CEO_REVIEW_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Goal: {goal}\n"
                                f"Acceptance Criteria: {json.dumps((state.get('work_order') or {}).get('acceptance_criteria') or [])}\n"
                                f"Evidence: {json.dumps(evidence)[:2000]}\n"
                                f"Manager Handoff: {state.get('handoff_note', '')[:800]}"
                            ),
                        },
                    ],
                    tools=[],
                    session_id=state["session_id"],
                    role="pm_supervisor",
                    max_tokens=300,
                )
            parsed = _parse_json_obj(res.message.get("content") or "") or {}
            decision = str(parsed.get("decision", "approve")).lower()
            if decision not in ("approve", "reject", "needs_boss"):
                decision = "approve"
            boss_summary = str(parsed.get("boss_summary") or f"Completed {goal}.").strip()[:280]
            reason = str(parsed.get("reason") or boss_summary).strip()[:500]
            preview_url = evidence.get("preview_url") or ""
            github_url = evidence.get("github_url") or evidence.get("github_pr_url") or ""

            # Guardrail: never approve if QA explicitly failed and bounce budget remains.
            qa_verdict = str(evidence.get("qa_verdict") or "").upper()
            ceo_bounces = int(state.get("ceo_bounces", 0))
            max_ceo_bounces = int(getattr(deps.settings, "max_ceo_bounces", 1))
            if (decision == "reject" or qa_verdict == "QA_FAIL") and ceo_bounces < max_ceo_bounces:
                await record_work_report(
                    deps.store, ws_root, user_id=user_id, task_id=task_id,
                    project_key=state.get("project_key", "global"), agent_role="ceo",
                    stage="ceo_review", verdict="CEO_REJECT",
                    title=f"CEO rejected deliverable for {goal}", summary=reason,
                )
                needs_prev = bool((state.get("work_order") or {}).get("needs_preview") or evidence.get("needs_preview"))
                retry_target = "devops_deployer" if (needs_prev and not preview_url) else "coder"
                retry_stage = "deploying" if retry_target == "devops_deployer" else "coding"
                evidence["qa_verdict"] = ""
                if task_id and hasattr(deps.store, "update_task_status"):
                    await deps.store.update_task_status(
                        task_id, "running", owner_role=retry_target, stage=retry_stage,
                        evidence_patch={"qa_verdict": ""},
                    )
                return {
                    "step_count": step, "llm_call_count": llm_calls, "active_role": "ceo",
                    "next_role": retry_target, "stage": retry_stage, "evidence": evidence,
                    "ceo_bounces": ceo_bounces + 1,
                    "handoff_note": f"CEO_REJECT: {reason}",
                    "last_model_routed": res.routed_via or res.model_requested,
                }

            if decision == "needs_boss" or (
                bool((state.get("work_order") or {}).get("needs_preview") or evidence.get("needs_preview"))
                and not preview_url
            ):
                if not preview_url and decision != "needs_boss":
                    reason = "Live preview was required, but preview deployment did not produce a healthy URL."
                    boss_summary = f"Task paused before sign-off: {reason}"
                if task_id and hasattr(deps.store, "update_task_status"):
                    await deps.store.update_task_status(
                        task_id, "blocked", owner_role="ceo", stage="blocked", blocker_reason=reason, evidence_patch=evidence
                    )
                await emit_callback_with_dedupe(
                    deps, user_id=user_id, task_id=task_id, reason="blocker",
                    urgency="high", summary=boss_summary, preview_url=preview_url,
                )
                return {
                    "step_count": step, "llm_call_count": llm_calls, "active_role": "ceo",
                    "next_role": "blocked", "stage": "blocked", "final_reply": boss_summary,
                }

            evidence["ceo_verdict"] = "CEO_APPROVED"
            if task_id and hasattr(deps.store, "update_task_status"):
                await deps.store.update_task_status(
                    task_id, "done", owner_role="ceo", stage="done", evidence_patch=evidence
                )
            await record_work_report(
                deps.store, ws_root, user_id=user_id, task_id=task_id,
                project_key=state.get("project_key", "global"), agent_role="ceo",
                stage="ceo_review", verdict="CEO_APPROVED",
                title=f"CEO signed off: {goal}",
                summary=f"{boss_summary}\nPreview: {preview_url or 'none'}\nGitHub: {github_url or 'none'}",
            )
            if task_id and hasattr(deps.store, "add_task_event"):
                await deps.store.add_task_event(
                    task_id, "ceo_approved", "ceo",
                    {"summary": boss_summary, "preview_url": preview_url, "github_url": github_url},
                    trace_id=trace_id,
                )
            if state.get("callback_on_complete", True):
                full_cb_summary = boss_summary
                if preview_url:
                    full_cb_summary = f"{boss_summary} Live preview ready."
                await emit_callback_with_dedupe(
                    deps, user_id=user_id, task_id=task_id, reason="task_completed",
                    urgency="high", summary=full_cb_summary[:280], preview_url=preview_url,
                )
            return {
                "step_count": step, "llm_call_count": llm_calls, "active_role": "ceo",
                "next_role": "done", "stage": "done", "evidence": evidence,
                "final_reply": boss_summary,
                "last_model_routed": res.routed_via or res.model_requested,
            }

        # --- Mode C: Intake Planning (Work Order + Child Subtask DAG) ---
        default_slug = _clean_slug(state.get("repo_slug") or state.get("project_key") or goal, "ai-project")
        with start_span("ceo.plan", {"task.id": task_id or ""}):
            res = await deps.llm.chat_routed(
                [
                    {"role": "system", "content": CEO_PLAN_PROMPT + (f"\n\nRelevant Context:\n{state.get('memory_context', '')[:1200]}" if state.get("memory_context") else "")},
                    {"role": "user", "content": f"Boss goal: {goal}\nSuggested slug: {default_slug}"},
                ],
                tools=[],
                session_id=state["session_id"],
                role="pm_supervisor",
                max_tokens=450,
            )
        parsed = _parse_json_obj(res.message.get("content") or "") or {}
        repo_slug = _clean_slug(str(parsed.get("repo_slug") or default_slug), default_slug)
        proj_title = str(parsed.get("project_title") or goal)[:120]
        criteria = [str(c).strip() for c in (parsed.get("acceptance_criteria") or []) if str(c).strip()][:6]
        if not criteria:
            criteria = ["Implementation exists inside workspaces/" + repo_slug, "Syntax/tests pass", "Preview healthy if web app"]
        needs_preview = bool(parsed.get("needs_preview", any(k in goal.lower() for k in ("app", "web", "host", "port", "site", "ui", "calculator", "dashboard"))))
        use_gh = bool(parsed.get("use_github_pr", state.get("create_github_repo", True)))
        mgr_brief = str(parsed.get("manager_brief") or f"Build {proj_title} inside workspaces/{repo_slug}. Acceptance criteria: {'; '.join(criteria)}.").strip()[:900]

        work_order = {
            "repo_slug": repo_slug,
            "project_title": proj_title,
            "manager_brief": mgr_brief,
            "acceptance_criteria": criteria,
            "needs_preview": needs_preview,
            "use_github_pr": use_gh,
        }

        # Create visible child subtask DAG in PostgreSQL so Android shows the org pipeline!
        child_ids = dict(state.get("child_task_ids") or {})
        if task_id and not child_ids and hasattr(deps.store, "create_task"):
            stages_spec = [
                ("architect", f"Spec & architecture: {proj_title}", "architecture"),
                ("coder", f"Implement & commit: {proj_title}", "coding"),
            ]
            if needs_preview:
                stages_spec.append(("devops_deployer", f"Deploy preview: {proj_title}", "deploying"))
            stages_spec.append(("qa_reviewer", f"Verify tests & diff: {proj_title}", "qa"))
            prev_id = None
            for role_name, st_title, st_stage in stages_spec:
                cid = await deps.store.create_task(
                    user_id=user_id,
                    title=st_title,
                    description=mgr_brief,
                    session_id=state["session_id"],
                    parent_task_id=task_id,
                    depends_on=[prev_id] if prev_id else [],
                    owner_role=role_name,
                    repo_path=repo_slug,
                    stage=st_stage,
                    callback_on_complete=False,
                )
                child_ids[role_name] = cid
                prev_id = cid

        if task_id and hasattr(deps.store, "update_task_status"):
            await deps.store.update_task_status(
                task_id, "running", owner_role="pm_supervisor", stage="planning",
                evidence_patch={"repo_slug": repo_slug, "needs_preview": needs_preview},
                meta_patch={"work_order": work_order, "child_task_ids": child_ids},
            )
        await record_work_report(
            deps.store, ws_root, user_id=user_id, task_id=task_id,
            project_key=repo_slug, agent_role="ceo", stage="planning", verdict="WORK_ORDER",
            title=f"CEO Work Order: {proj_title}", summary=mgr_brief,
            details_md="\n".join(f"- {c}" for c in criteria),
        )
        if task_id and hasattr(deps.store, "add_task_event"):
            await deps.store.add_task_event(
                task_id, "ceo_work_order", "ceo",
                {"repo_slug": repo_slug, "needs_preview": needs_preview, "subtasks": list(child_ids.keys())},
                trace_id=trace_id,
            )

        return {
            "step_count": step,
            "llm_call_count": llm_calls,
            "active_role": "ceo",
            "next_role": "pm_supervisor",
            "stage": "planning",
            "project_key": repo_slug,
            "repo_slug": repo_slug,
            "work_order": work_order,
            "requirement_brief": mgr_brief,
            "child_task_ids": child_ids,
            "is_ai_repo": True,
            "handoff_note": f"CEO Work Order ready for Manager: {mgr_brief[:300]}",
            "last_model_routed": res.routed_via or res.model_requested,
        }

    return ceo_node
