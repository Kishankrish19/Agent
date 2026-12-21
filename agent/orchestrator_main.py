"""Background LangGraph orchestrator worker (agent-orchestrator.service).

Claims queued tasks from PostgreSQL via FOR UPDATE SKIP LOCKED, runs the multi-agent
StateGraph with AsyncPostgresSaver, emits outbound callback events to Redis, refreshes
rolling session summaries, prunes old OTel spans, and maintains presence:orchestrator.
"""
from __future__ import annotations

import asyncio
import logging
import signal
import time

from langgraph.types import Command

from .config import load_apps, load_settings
from .embeddings import configure_embeddings
from .graph import GraphDeps, build_company_graph, open_postgres_checkpointer
from .graph.supervisor import emit_callback_with_dedupe
from .hot_state import HotState
from .hub import ToolHub
from .llm import LLM
from .memory import MemoryInjector, maybe_refresh_summary
from .observability import current_trace_id, init_observability, shutdown_observability, start_span
from .store import PostgresStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("agent.orchestrator")

HEARTBEAT_KEY = "presence:orchestrator"
HEARTBEAT_TTL_SEC = 30
MAINTENANCE_INTERVAL_SEC = 3600


async def _process_task(graph, store: PostgresStore, hot_state: HotState | None, task: dict) -> None:
    task_id = task["id"]
    user_id = task["user_id"]
    session_id = task.get("session_id") or f"task_{task_id}"
    config = {"configurable": {"thread_id": session_id}}

    with start_span("orchestrator.task", {"task.id": task_id, "user.id": user_id, "session.id": session_id}):
        tid = current_trace_id()
        # Ensure backing session row exists so approvals/session_messages foreign keys succeed.
        if await store.load_session(user_id, session_id) is None:
            await store.save_session(user_id, session_id, store.empty_state())
        await store.add_task_event(task_id, "claimed", "pm_supervisor", {"session_id": session_id}, trace_id=tid)

        # If task has a pending approval resolution recorded, resume exact checkpoint.
        snap = await graph.aget_state(config)
        resume_payload = None
        if snap and getattr(snap, "interrupts", None):
            intr = snap.interrupts[0].value
            if isinstance(intr, dict) and intr.get("type") == "approval_required" and intr.get("approval_id"):
                ap = await store.get_approval(user_id, intr["approval_id"])
                if ap and ap["status"] in ("approved", "declined"):
                    resume_payload = {"approve": ap["status"] == "approved", "decided_via": "api"}
                else:
                    await store.update_task_status(task_id, "waiting_approval")
                    return

        if resume_payload is not None:
            result = await graph.ainvoke(Command(resume=resume_payload), config=config)
        else:
            meta = task.get("meta_json") or {}
            boss_notes = str(meta.get("boss_instructions") or "").strip()
            goal_text = f"{task['title']}\n\n{task.get('description') or ''}".strip()
            if boss_notes:
                goal_text += f"\n\nBoss instructions: {boss_notes}"
            # Restore saved work_order & child subtasks from DB so restarts advance cleanly instead of regressing to CEO.
            full_task = await store.get_task(user_id, task_id) if hasattr(store, "get_task") else None
            children = (full_task or {}).get("children") or []
            child_ids = dict(meta.get("child_task_ids") or {c["owner_role"]: c["id"] for c in children})
            saved_wo = meta.get("work_order") or {}
            evidence = dict(task.get("evidence_json") or {})
            start_role = task.get("owner_role") or "ceo"
            start_stage = task.get("stage") or "intake"
            if children:
                child_status = {c["owner_role"]: c["status"] for c in children}
                if child_status.get("qa_reviewer") == "done" and evidence.get("qa_verdict"):
                    start_role, start_stage = "ceo", "ceo_review"
                elif child_status.get("devops_deployer") == "done" or evidence.get("preview_url"):
                    start_role, start_stage = "qa_reviewer", "qa"
                elif child_status.get("coder") == "done":
                    need_prev = bool(saved_wo.get("needs_preview", evidence.get("needs_preview")))
                    start_role, start_stage = ("devops_deployer", "deploying") if need_prev else ("qa_reviewer", "qa")
                elif child_status.get("architect") == "done":
                    start_role, start_stage = "coder", "coding"
                else:
                    start_role, start_stage = "architect", "architecture"
            if snap and getattr(snap, "values", None) and snap.values.get("next_role") == "blocked":
                config = {"configurable": {"thread_id": f"{session_id}:r{int(time.time())}"}}
            initial_state = {
                "session_id": session_id,
                "user_id": user_id,
                "project_key": saved_wo.get("repo_slug") or task.get("repo_path") or "global",
                "repo_slug": saved_wo.get("repo_slug") or task.get("repo_path") or "",
                "channel": "task_queue",
                "active_role": start_role,
                "next_role": start_role,
                "stage": start_stage,
                "messages": [{"role": "user", "content": goal_text}],
                "active_task_id": task_id,
                "task_goal": goal_text,
                "boss_instructions": boss_notes,
                "work_order": saved_wo,
                "requirement_brief": saved_wo.get("manager_brief", ""),
                "child_task_ids": child_ids,
                "evidence": evidence,
                "callback_on_complete": bool(task.get("callback_on_complete", True)),
                "create_github_repo": bool(meta.get("create_github_repo", True)),
                "is_ai_repo": bool(meta.get("is_ai_repo", True)),
                "qa_bounces": 0,
                "ceo_bounces": 0,
                "escalation_rounds": 0,
                "role_tool_calls": {},
                "step_count": 0,
                "llm_call_count": 0,
                "started_at_ts": time.monotonic(),
                "approved_call_ids": [],
                "events": [],
                "trace_id": tid,
            }
            try:
                result = await graph.ainvoke(initial_state, config=config)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {str(exc)[:320]}"
                log.exception("Graph execution failed for task %s", task_id)
                await store.update_task_status(
                    task_id,
                    "blocked",
                    owner_role=start_role,
                    stage="blocked",
                    blocker_reason=f"Execution error: {err_msg}",
                )
                await store.add_task_event(
                    task_id, "blocked", start_role, {"error": err_msg}, trace_id=tid,
                )
                if hot_state is not None:
                    from types import SimpleNamespace
                    await emit_callback_with_dedupe(
                        SimpleNamespace(hot_state=hot_state),
                        user_id=user_id,
                        task_id=task_id,
                        reason="blocker",
                        urgency="high",
                        summary=f"Task {task['title']} hit an error: {err_msg[:180]}",
                    )
                return

        # Check whether the run paused at an HITL interrupt().
        after = await graph.aget_state(config)
        if after and getattr(after, "interrupts", None):
            intr_val = after.interrupts[0].value
            await store.update_task_status(task_id, "waiting_approval")
            await store.add_task_event(task_id, "interrupted", "pm_supervisor", intr_val if isinstance(intr_val, dict) else {}, trace_id=tid)
            log.info("Task %s paused for HITL interrupt", task_id)
            return

        next_role = result.get("next_role", "done")
        final_status = "blocked" if next_role == "blocked" else "done"
        final_reply = result.get("final_reply") or ""
        await store.update_task_status(
            task_id,
            final_status,
            owner_role=result.get("active_role", "pm_supervisor"),
            stage="blocked" if final_status == "blocked" else "done",
            blocker_reason=final_reply if final_status == "blocked" else None,
        )
        await store.add_task_event(
            task_id,
            final_status,
            result.get("active_role", "pm_supervisor"),
            {"reply": final_reply[:400]},
            trace_id=tid,
        )
        if final_status == "blocked" and hot_state is not None:
            from types import SimpleNamespace
            await emit_callback_with_dedupe(
                SimpleNamespace(hot_state=hot_state),
                user_id=user_id,
                task_id=task_id,
                reason="blocker",
                urgency="high",
                summary=(final_reply or f"Task {task['title']} is blocked and needs your input.")[:260],
            )
        log.info("Task %s finished with status=%s", task_id, final_status)


async def run_worker() -> None:
    settings = load_settings()
    if settings.storage_backend != "postgres":
        raise SystemExit("agent-orchestrator requires STORAGE_BACKEND=postgres")

    init_observability(settings, service_name="agent-orchestrator")
    configure_embeddings(
        enabled=settings.embeddings_enabled,
        model_name=settings.embeddings_model,
        cache_dir=settings.embeddings_cache_dir,
    )
    store = PostgresStore(settings.postgres_dsn, settings.vault_key, min_size=1, max_size=6)
    await store.start()

    hot_state = None
    if settings.redis_url:
        hot_state = HotState(settings.redis_url)
        await hot_state.start()

    hub = ToolHub(load_apps(settings.apps_file))
    await hub.start()

    llm = LLM(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        model_fast=settings.llm_model_fast,
        model_smart=settings.llm_model_smart,
        model_code=settings.llm_model_code,
        model_review=settings.llm_model_review,
        model_reliable=settings.llm_model_reliable,
    )
    memory = MemoryInjector(settings)
    cp_pool, checkpointer = await open_postgres_checkpointer(settings.postgres_dsn)
    deps = GraphDeps(settings=settings, store=store, hub=hub, llm=llm, memory=memory, hot_state=hot_state)
    graph = build_company_graph(deps, checkpointer=checkpointer)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    last_maintenance = 0.0
    # Recover any parent tasks left stuck in 'running' by a previous crash or SIGKILL.
    try:
        recovered = await store.requeue_orphaned_running_tasks()
        if recovered:
            log.info("Recovered %d orphaned running task(s): %s", len(recovered), recovered)
    except Exception as exc:
        log.warning("Orphan recovery check failed: %s", type(exc).__name__)

    log.info("agent-orchestrator started (poll=%.1fs)", settings.orchestrator_poll_sec)

    async def _heartbeat_loop() -> None:
        while not stop_event.is_set():
            if hot_state is not None:
                try:
                    await hot_state.client.set(HEARTBEAT_KEY, str(int(time.time())), ex=HEARTBEAT_TTL_SEC)
                except Exception as exc:
                    log.warning("Heartbeat update failed: %s", type(exc).__name__)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                pass

    hb_task = asyncio.create_task(_heartbeat_loop()) if hot_state is not None else None
    active_task_id: str | None = None
    active_coro: asyncio.Task | None = None
    try:
        while not stop_event.is_set():
            try:
                task = await store.claim_next_task()
                if task is not None:
                    active_task_id = task["id"]
                    active_coro = asyncio.create_task(_process_task(graph, store, hot_state, task))
                    stop_wait = asyncio.create_task(stop_event.wait())
                    done, pending = await asyncio.wait({active_coro, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
                    for p in pending:
                        p.cancel()
                    if stop_wait in done and active_coro not in done:
                        active_coro.cancel()
                        try:
                            await active_coro
                        except (asyncio.CancelledError, Exception):
                            pass
                        await store.update_task_status(active_task_id, "queued")
                        log.info("Requeued in-flight task %s on graceful shutdown", active_task_id)
                        break
                    await active_coro
                    active_task_id = None
                    active_coro = None
                    continue
            except asyncio.CancelledError:
                if active_task_id:
                    await store.update_task_status(active_task_id, "queued")
                raise
            except Exception:
                active_task_id = None
                active_coro = None
                log.exception("Task execution error")

            now = time.monotonic()
            if now - last_maintenance >= MAINTENANCE_INTERVAL_SEC:
                last_maintenance = now
                try:
                    pruned = await store.prune_otel_spans(settings.otel_retention_days)
                    if pruned:
                        log.info("Pruned %d expired otel_spans rows", pruned)
                    for sid, uid, st in await store.list_sessions_needing_summary(limit=5):
                        await maybe_refresh_summary(store, llm, user_id=uid, session_id=sid, messages=st.get("messages") or [])
                    # Reap expired hosted previews cleanly.
                    for exp in await store.list_expired_previews():
                        pid = exp.get("pid")
                        if pid and int(pid) > 1:
                            try:
                                import os as _os
                                _os.kill(int(pid), signal.SIGTERM)
                            except OSError:
                                pass
                        await store.stop_preview_record(exp["slug"], status="expired")
                        log.info("Expired preview slug=%s", exp["slug"])
                except Exception as exc:
                    log.warning("Maintenance pass failed: %s", type(exc).__name__)

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=settings.orchestrator_poll_sec)
            except asyncio.TimeoutError:
                pass
    finally:
        log.info("agent-orchestrator shutting down")
        if hb_task is not None:
            hb_task.cancel()
            try:
                await hb_task
            except (asyncio.CancelledError, Exception):
                pass
        await hub.stop()
        await llm.close()
        await cp_pool.close()
        if hot_state is not None:
            await hot_state.close()
        await store.close()
        shutdown_observability()


if __name__ == "__main__":
    asyncio.run(run_worker())
