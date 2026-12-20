"""The agent's own HTTP API, for web apps, Android apps or anything else."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import io
import json
import logging
import mimetypes
import os
import re
import signal
import time
import zipfile
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .config import ROOT, load_apps, load_settings
from .embeddings import configure_embeddings
from .hot_state import HotState
from .hub import ToolHub
from .llm import LLM
from .loop import Agent, add_user_message, answer_call, unanswered_calls
from .memory import MemoryInjector
from .observability import (
    current_trace_id,
    init_observability,
    shutdown_observability,
    start_span,
)
from .store import Store, build_store

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("agent.api")

settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_observability(settings)
    configure_embeddings(
        enabled=settings.embeddings_enabled,
        model_name=settings.embeddings_model,
        cache_dir=settings.embeddings_cache_dir,
    )
    app.state.store = build_store(settings)
    await app.state.store.start()
    app.state.hot_state = None
    if settings.redis_url:
        hot = HotState(settings.redis_url)
        await hot.start()
        app.state.hot_state = hot
    app.state.hub = ToolHub(load_apps(settings.apps_file))
    app.state.llm = LLM(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        model_fast=settings.llm_model_fast,
        model_smart=settings.llm_model_smart,
        model_code=settings.llm_model_code,
        model_review=settings.llm_model_review,
        model_reliable=settings.llm_model_reliable,
    )
    app.state.agent = Agent(settings, app.state.store, app.state.hub, app.state.llm)
    app.state.memory = MemoryInjector(settings)
    app.state.locks = defaultdict(asyncio.Lock)  # one run at a time per session
    app.state.tasks = set()
    app.state.cp_pool = None
    app.state.graph = None
    await app.state.hub.start()
    if settings.orchestrator_engine == "langgraph":
        from langgraph.checkpoint.memory import MemorySaver

        from .graph import GraphDeps, build_company_graph, open_postgres_checkpointer

        if settings.storage_backend == "postgres":
            cp_pool, checkpointer = await open_postgres_checkpointer(settings.postgres_dsn)
            app.state.cp_pool = cp_pool
        else:
            checkpointer = MemorySaver()
        deps = GraphDeps(
            settings=settings,
            store=app.state.store,
            hub=app.state.hub,
            llm=app.state.llm,
            memory=app.state.memory,
            hot_state=app.state.hot_state,
        )
        app.state.graph = build_company_graph(deps, checkpointer=checkpointer)
        log.info("Orchestrator engine: langgraph")
    else:
        log.info("Orchestrator engine: legacy")
    yield
    await asyncio.gather(*app.state.tasks, return_exceptions=True)
    await app.state.hub.stop()
    await app.state.llm.close()
    if app.state.cp_pool is not None:
        await app.state.cp_pool.close()
    if app.state.hot_state is not None:
        await app.state.hot_state.close()
    await app.state.store.close()
    shutdown_observability()


app = FastAPI(title="Agent Hub", lifespan=lifespan)
if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["*"], allow_headers=["Authorization", "Content-Type"])


def current_user(request: Request) -> str:
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    for key, user in settings.api_keys.items():
        if hmac.compare_digest(token.encode(), key.encode()):
            return user
    raise HTTPException(401, "Missing or wrong API key")


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None
    channel: str = Field(default="http", pattern="^(http|voice)$")
    project_key: str = Field(default="global", max_length=80)


class CredentialsIn(BaseModel):
    values: dict[str, str]


class ApprovalIn(BaseModel):
    approve: bool


class TaskCreateIn(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=8000)
    session_id: str | None = None
    repo_path: str | None = None
    priority: int = Field(default=5, ge=1, le=9)
    depends_on: list[str] = Field(default_factory=list)
    callback_on_complete: bool = True
    create_github_repo: bool = True


class TaskActionIn(BaseModel):
    action: str = Field(pattern="^(pause|resume|cancel)$")


class MemoryCreateIn(BaseModel):
    project_key: str = Field(default="global", max_length=80)
    kind: str = Field(pattern="^(brief|invariant|decision|preference|summary|pa_note|report)$")
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=8000)
    pinned: bool = False


class CallTokenIn(BaseModel):
    session_id: str | None = None
    room_name: str | None = None
    greeting_text: str | None = Field(default=None, max_length=320)


class PushTokenIn(BaseModel):
    platform: str = Field(pattern="^android$")
    device_id: str = Field(min_length=1, max_length=120)
    push_token: str = Field(min_length=16, max_length=4096)
    device_label: str = Field(default="", max_length=120)


class CallDeclineIn(BaseModel):
    reason: str = Field(default="dismiss", max_length=120)


# --- running the legacy agent ------------------------------------------------
async def run_agent(
    request: Request,
    user: str,
    session_id: str,
    prepare,
    stream: bool,
    create: bool = False,
    user_message: str | None = None,
):
    state_app = request.app.state
    lock = state_app.locks[(user, session_id)]
    if lock.locked():
        raise HTTPException(409, "This session is still working on the previous request")
    await lock.acquire()
    try:
        state = await state_app.store.load_session(user, session_id)
        if state is None:
            if not create:
                raise HTTPException(404, "No such session")
            state = state_app.store.empty_state()
        outcome = prepare(state)
        if inspect.isawaitable(outcome):
            await outcome
        await state_app.store.save_session(user, session_id, state)
    except BaseException:
        lock.release()
        raise

    queue: asyncio.Queue = asyncio.Queue()

    async def worker():
        # Runs to completion even if the phone drops its connection mid-action.
        with start_span("agent.turn", {"session.id": session_id, "user.id": user}):
            if user_message is not None:
                try:
                    await state_app.store.append_message(
                        session_id=session_id,
                        user_id=user,
                        role="user",
                        speaker="mobile_owner",
                        content=user_message,
                        trace_id=current_trace_id(),
                    )
                except Exception as exc:
                    log.warning("Failed to append user transcript: %s", type(exc).__name__)
            try:
                async for event in state_app.agent.run(user, session_id, state):
                    queue.put_nowait(event)
            except Exception:
                log.exception("Agent run failed")
                queue.put_nowait({"type": "error", "message": "Internal error, see server log"})
            finally:
                lock.release()
                queue.put_nowait(None)

    task = asyncio.create_task(worker())
    state_app.tasks.add(task)
    task.add_done_callback(state_app.tasks.discard)

    if stream:
        async def sse():
            yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
            while (event := await queue.get()) is not None:
                yield f"data: {json.dumps(event)}\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    result = {"session_id": session_id, "status": "completed",
              "reply": None, "action_required": None, "steps": []}
    while (event := await queue.get()) is not None:
        kind = event["type"]
        if kind == "reply":
            result["reply"] = event["text"]
        elif kind == "error":
            result.update(status="error", reply=event["message"])
        elif kind in ("credentials_required", "approval_required"):
            result.update(status=kind, action_required=event)
        else:
            result["steps"].append(event)
    return result


# --- running the LangGraph orchestrator --------------------------------------
async def run_graph_turn(
    request: Request,
    user: str,
    session_id: str,
    graph_input: Any,
    stream: bool,
    *,
    create: bool = False,
    user_message: str | None = None,
):
    from langgraph.types import Command

    state_app = request.app.state
    lock = state_app.locks[(user, session_id)]
    if lock.locked():
        raise HTTPException(409, "This session is still working on the previous request")
    await lock.acquire()
    try:
        sess = await state_app.store.load_session(user, session_id)
        if sess is None:
            if not create:
                raise HTTPException(404, "No such session")
            sess = state_app.store.empty_state()
        if user_message is not None:
            sess["messages"].append({"role": "user", "content": user_message})
        await state_app.store.save_session(user, session_id, sess)

        config = {"configurable": {"thread_id": session_id}}
        with start_span("agent.turn", {"session.id": session_id, "user.id": user, "engine": "langgraph"}):
            tid = current_trace_id()
            if user_message is not None:
                try:
                    await state_app.store.append_message(
                        session_id=session_id,
                        user_id=user,
                        role="user",
                        speaker="mobile_owner",
                        content=user_message,
                        trace_id=tid,
                    )
                except Exception as exc:
                    log.warning("Failed to append user transcript: %s", type(exc).__name__)
            if isinstance(graph_input, Command):
                out = await state_app.graph.ainvoke(graph_input, config=config)
            else:
                graph_input["trace_id"] = tid
                out = await state_app.graph.ainvoke(graph_input, config=config)

            snap = await state_app.graph.aget_state(config)
            intr = snap.interrupts[0].value if (snap and getattr(snap, "interrupts", None)) else None

            if intr and isinstance(intr, dict):
                status = intr.get("type", "approval_required")
                sess["pending"] = intr
                await state_app.store.save_session(user, session_id, sess)
                result = {
                    "session_id": session_id,
                    "status": status,
                    "reply": None,
                    "action_required": intr,
                    "steps": out.get("events") or [],
                }
            else:
                reply_text = out.get("final_reply") or "Done."
                sess["pending"] = None
                sess["messages"].append({"role": "assistant", "content": reply_text})
                await state_app.store.save_session(user, session_id, sess)
                try:
                    await state_app.store.append_message(
                        session_id=session_id,
                        user_id=user,
                        role="assistant",
                        speaker=out.get("active_role", "pm_supervisor"),
                        content=reply_text,
                        model_used=out.get("last_model_routed"),
                        trace_id=tid,
                    )
                except Exception as exc:
                    log.warning("Failed to append assistant transcript: %s", type(exc).__name__)
                result = {
                    "session_id": session_id,
                    "status": "completed",
                    "reply": reply_text,
                    "action_required": None,
                    "steps": out.get("events") or [],
                }
    finally:
        lock.release()

    if stream:
        async def sse():
            yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
            for ev in result["steps"]:
                yield f"data: {json.dumps(ev)}\n\n"
            if result["action_required"]:
                yield f"data: {json.dumps(result['action_required'])}\n\n"
            elif result["reply"] is not None:
                yield f"data: {json.dumps({'type': 'reply', 'text': result['reply']})}\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")
    return result


# --- existing endpoints ------------------------------------------------------
@app.post("/v1/chat")
async def chat(body: ChatIn, request: Request, stream: bool = False, user: str = Depends(current_user)):
    session_id = body.session_id or Store.new_session_id()
    if request.app.state.graph is not None:
        existing = await request.app.state.store.load_session(user, session_id) if body.session_id else None
        msgs = list((existing or {}).get("messages") or [])
        msgs.append({"role": "user", "content": body.message})
        graph_in = {
            "session_id": session_id,
            "user_id": user,
            "project_key": body.project_key,
            "channel": body.channel,
            "messages": msgs,
            "task_goal": body.message,
            "qa_bounces": 0,
            "step_count": 0,
            "approved_call_ids": [],
            "events": [],
        }
        return await run_graph_turn(
            request, user, session_id, graph_in, stream,
            create=body.session_id is None, user_message=body.message,
        )
    return await run_agent(
        request, user, session_id,
        lambda state: add_user_message(state, body.message),
        stream, create=body.session_id is None, user_message=body.message,
    )


@app.post("/v1/sessions/{session_id}/credentials")
async def give_credentials(session_id: str, body: CredentialsIn, request: Request,
                           stream: bool = False, user: str = Depends(current_user)):
    if request.app.state.graph is not None:
        from langgraph.types import Command

        sess = await request.app.state.store.load_session(user, session_id)
        if sess is None:
            raise HTTPException(404, "No such session")
        pending = sess.get("pending")
        if not pending or pending.get("type") != "credentials_required":
            raise HTTPException(409, "This session is not waiting for credentials")
        missing = [f["name"] for f in pending["fields"] if not body.values.get(f["name"])]
        if missing:
            raise HTTPException(422, f"Missing fields: {', '.join(missing)}")
        values = {f["name"]: body.values[f["name"]] for f in pending["fields"]}
        return await run_graph_turn(request, user, session_id, Command(resume={"values": values}), stream)

    async def prepare(state):
        pending = state["pending"]
        if not pending or pending["type"] != "credentials_required":
            raise HTTPException(409, "This session is not waiting for credentials")
        missing = [f["name"] for f in pending["fields"] if not body.values.get(f["name"])]
        if missing:
            raise HTTPException(422, f"Missing fields: {', '.join(missing)}")
        values = {f["name"]: body.values[f["name"]] for f in pending["fields"]}
        await request.app.state.store.set_credentials(user, pending["app"], values)
        state["pending"] = None

    return await run_agent(request, user, session_id, prepare, stream)


@app.post("/v1/sessions/{session_id}/approval")
async def give_approval(session_id: str, body: ApprovalIn, request: Request,
                        stream: bool = False, user: str = Depends(current_user)):
    if request.app.state.graph is not None:
        from langgraph.types import Command

        sess = await request.app.state.store.load_session(user, session_id)
        if sess is None:
            raise HTTPException(404, "No such session")
        pending = sess.get("pending")
        if not pending or pending.get("type") != "approval_required":
            raise HTTPException(409, "This session is not waiting for approval")
        return await run_graph_turn(
            request, user, session_id,
            Command(resume={"approve": body.approve, "decided_via": "http"}),
            stream,
        )

    def prepare(state):
        pending = state["pending"]
        if not pending or pending["type"] != "approval_required":
            raise HTTPException(409, "This session is not waiting for approval")
        if body.approve:
            state["approved"].append(pending["call_id"])
        else:
            call = unanswered_calls(state["messages"])[0]
            answer_call(state, call, "Not run: the user declined this action.")
        state["pending"] = None

    return await run_agent(request, user, session_id, prepare, stream)


@app.get("/v1/sessions/{session_id}")
async def get_session(session_id: str, request: Request, user: str = Depends(current_user)):
    state = await request.app.state.store.load_session(user, session_id)
    if state is None:
        raise HTTPException(404, "No such session")
    messages = [{"role": m["role"], "content": m["content"]} for m in state["messages"]
                if m["role"] in ("user", "assistant") and m.get("content")]
    return {"session_id": session_id, "messages": messages, "action_required": state["pending"]}


@app.delete("/v1/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str, request: Request, user: str = Depends(current_user)):
    await request.app.state.store.delete_session(user, session_id)


@app.get("/v1/apps")
async def list_apps(request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    out = []
    for name, c in request.app.state.hub.apps.items():
        saved = await store.get_credentials(user, name) is not None
        out.append({"name": name, "description": c.config.description, "connected": c.connected,
                    "tools": sorted(c.tools), "auth_fields": c.config.auth_fields,
                    "credentials_saved": saved})
    return out


@app.delete("/v1/apps/{name}/credentials", status_code=204)
async def forget_credentials(name: str, request: Request, user: str = Depends(current_user)):
    await request.app.state.store.delete_credentials(user, name)


# --- Phase C endpoints: tasks, approvals, shared memories --------------------
@app.get("/v1/tasks")
async def list_tasks(
    request: Request,
    status: str | None = None,
    parent_only: bool = False,
    user: str = Depends(current_user),
):
    store = request.app.state.store
    if not hasattr(store, "list_tasks"):
        raise HTTPException(501, "Tasks require STORAGE_BACKEND=postgres")
    return await store.list_tasks(user, status=status, parent_only=parent_only)


@app.post("/v1/tasks", status_code=201)
async def create_task(body: TaskCreateIn, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "create_task"):
        raise HTTPException(501, "Tasks require STORAGE_BACKEND=postgres")
    raw_slug = body.repo_path or body.title
    slug = re.sub(r"[^a-z0-9]+", "-", raw_slug.lower()).strip("-")[:40] or "ai-project"
    tid = await store.create_task(
        user_id=user,
        title=body.title,
        description=body.description,
        session_id=body.session_id,
        owner_role="ceo",
        repo_path=slug,
        priority=body.priority,
        depends_on=body.depends_on,
        stage="intake",
        callback_on_complete=body.callback_on_complete,
        meta_json={"create_github_repo": body.create_github_repo, "requested_via": "http_api"},
    )
    return {"id": tid, "status": "queued", "stage": "intake", "owner_role": "ceo", "repo_slug": slug}


@app.get("/v1/tasks/{task_id}")
async def get_task(task_id: str, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "get_task"):
        raise HTTPException(501, "Tasks require STORAGE_BACKEND=postgres")
    task = await store.get_task(user, task_id)
    if task is None:
        raise HTTPException(404, "No such task")
    return task


@app.post("/v1/tasks/{task_id}/action")
async def task_action(task_id: str, body: TaskActionIn, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "update_task_status"):
        raise HTTPException(501, "Tasks require STORAGE_BACKEND=postgres")
    status_map = {"pause": "blocked", "resume": "queued", "cancel": "cancelled"}
    new_status = status_map[body.action]
    await store.update_task_status(task_id, new_status, user_id=user)
    return {"id": task_id, "status": new_status}


@app.get("/v1/approvals")
async def list_approvals(request: Request, status: str = "pending", user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "list_approvals"):
        raise HTTPException(501, "Approvals require STORAGE_BACKEND=postgres")
    return await store.list_approvals(user, status=status)


@app.post("/v1/approvals/{approval_id}")
async def decide_approval(approval_id: str, body: ApprovalIn, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "get_approval"):
        raise HTTPException(501, "Approvals require STORAGE_BACKEND=postgres")
    ap = await store.get_approval(user, approval_id)
    if ap is None:
        raise HTTPException(404, "No such approval")
    if ap["status"] != "pending":
        raise HTTPException(409, f"Approval already {ap['status']}")
    await store.resolve_approval(user, approval_id, body.approve, decided_via="http")
    # Background task approvals resume cleanly inside agent-orchestrator.service.
    if ap.get("task_id"):
        await store.update_task_status(ap["task_id"], "queued", user_id=user)
        return {"approval_id": approval_id, "status": "approved" if body.approve else "declined", "task_requeued": True}
    if ap.get("session_id") and request.app.state.graph is not None:
        from langgraph.types import Command

        return await run_graph_turn(
            request, user, ap["session_id"],
            Command(resume={"approve": body.approve, "decided_via": "http"}),
            stream=False,
        )
    return {"approval_id": approval_id, "status": "approved" if body.approve else "declined"}


@app.get("/v1/memories")
async def list_memories(request: Request, project_key: str | None = None, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "list_memories"):
        raise HTTPException(501, "Memories require STORAGE_BACKEND=postgres")
    return await store.list_memories(user, project_key=project_key)


@app.get("/v1/memories/search")
async def search_memories_endpoint(
    q: str,
    request: Request,
    project_key: str | None = None,
    limit: int = 8,
    user: str = Depends(current_user),
):
    store = request.app.state.store
    lim = min(max(1, limit), 25)
    if hasattr(store, "hybrid_search_memories"):
        return await store.hybrid_search_memories(user, q, project_key=project_key, limit=lim)
    if hasattr(store, "search_memories"):
        return await store.search_memories(user, q, project_key=project_key, limit=lim)
    raise HTTPException(501, "Memories require STORAGE_BACKEND=postgres")


# --- Phase F endpoints: company dashboard, reports, escalations, previews, ZIPs ---
_ZIP_EXCLUDED_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache"})
_ZIP_EXCLUDED_PATTERNS = (".env", ".env.*", "*.key", "*.pem", "*.p12", "*.db", "*.db-*", "*.sqlite*")


def _sign_download_token(user: str, slug: str, exp: int) -> str:
    msg = f"dl:{user}:{slug}:{exp}".encode("utf-8")
    return hmac.new(settings.vault_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()[:32]


def _is_zip_excluded(rel_path: Path) -> bool:
    import fnmatch

    for part in rel_path.parts:
        if part in _ZIP_EXCLUDED_DIRS:
            return True
    name = rel_path.name.lower()
    if name == ".env.example":
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in _ZIP_EXCLUDED_PATTERNS)


def _dir_size_bytes(directory: Path) -> tuple[int, int]:
    total = 0
    files = 0
    for p in directory.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(directory)
        if _is_zip_excluded(rel):
            continue
        files += 1
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return files, total


def _build_project_zip(directory: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(directory.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(directory)
            if _is_zip_excluded(rel):
                continue
            zf.write(p, arcname=f"{directory.name}/{rel.as_posix()}")
    return buf.getvalue()


@app.get("/v1/reports")
async def list_reports_endpoint(
    request: Request,
    task_id: str | None = None,
    project_key: str | None = None,
    limit: int = 40,
    user: str = Depends(current_user),
):
    store = request.app.state.store
    if not hasattr(store, "list_work_reports"):
        raise HTTPException(501, "Reports require STORAGE_BACKEND=postgres")
    return await store.list_work_reports(user, task_id=task_id, project_key=project_key, limit=min(max(1, limit), 100))


@app.get("/v1/escalations")
async def list_escalations_endpoint(
    request: Request,
    task_id: str | None = None,
    decision: str | None = None,
    limit: int = 40,
    user: str = Depends(current_user),
):
    store = request.app.state.store
    if not hasattr(store, "list_escalations"):
        raise HTTPException(501, "Escalations require STORAGE_BACKEND=postgres")
    return await store.list_escalations(user, task_id=task_id, decision=decision, limit=min(max(1, limit), 100))


@app.get("/v1/calls")
async def list_calls_endpoint(request: Request, limit: int = 25, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "list_callbacks"):
        raise HTTPException(501, "Call history requires STORAGE_BACKEND=postgres")
    return await store.list_callbacks(user, limit=min(max(1, limit), 100))


@app.get("/v1/previews")
async def list_previews_endpoint(request: Request, status: str | None = None, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "list_previews"):
        raise HTTPException(501, "Previews require STORAGE_BACKEND=postgres")
    return await store.list_previews(user_id=user, status=status)


@app.post("/v1/previews/{slug}/stop")
async def stop_preview_endpoint(slug: str, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "get_preview"):
        raise HTTPException(501, "Previews require STORAGE_BACKEND=postgres")
    prev = await store.get_preview(slug, user_id=user)
    if not prev:
        raise HTTPException(404, "No such preview")
    pid = prev.get("pid")
    if pid and int(pid) > 1:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass
    await store.stop_preview_record(slug, status="stopped")
    return {"ok": True, "slug": slug, "status": "stopped"}


@app.get("/v1/projects")
async def list_projects(request: Request, user: str = Depends(current_user)):
    ws_root = settings.workspaces_root.resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    previews_by_slug: dict[str, dict[str, Any]] = {}
    if hasattr(request.app.state.store, "list_previews"):
        for p in await request.app.state.store.list_previews(user_id=user):
            previews_by_slug[p["slug"]] = p
    projects = []
    for entry in sorted(ws_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        files_count, size_bytes = _dir_size_bytes(entry)
        prev = previews_by_slug.get(entry.name) or {}
        projects.append(
            {
                "slug": entry.name,
                "files_count": files_count,
                "size_bytes": size_bytes,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(entry.stat().st_mtime)),
                "preview_status": prev.get("status"),
                "preview_url": prev.get("public_url"),
                "github_url": prev.get("github_url"),
                "download_path": f"/v1/projects/{entry.name}/download",
            }
        )
    return projects


@app.post("/v1/projects/{slug}/download-link")
async def create_download_link(slug: str, user: str = Depends(current_user)):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", slug) or slug.startswith("_"):
        raise HTTPException(400, "Invalid project slug")
    ws_root = settings.workspaces_root.resolve()
    target = (ws_root / slug).resolve()
    if not target.is_relative_to(ws_root) or not target.is_dir():
        raise HTTPException(404, "Project not found")
    exp = int(time.time()) + 600  # 10 min signed link for mobile DownloadManager / browser
    sig = _sign_download_token(user, slug, exp)
    url = f"{settings.api_public_base_url}/v1/projects/{slug}/download?u={user}&exp={exp}&sig={sig}"
    return {"slug": slug, "url": url, "expires_at": exp}


@app.get("/v1/projects/{slug}/download")
async def download_project_zip(slug: str, request: Request, u: str = "", exp: int = 0, sig: str = ""):
    # Allow either Bearer API key OR short-lived HMAC signed link.
    if sig and exp and u:
        if time.time() > exp:
            raise HTTPException(410, "Download link expired")
        expected = _sign_download_token(u, slug, exp)
        if not hmac.compare_digest(sig.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(403, "Invalid download signature")
    else:
        current_user(request)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", slug) or slug.startswith("_"):
        raise HTTPException(400, "Invalid project slug")
    ws_root = settings.workspaces_root.resolve()
    target = (ws_root / slug).resolve()
    if not target.is_relative_to(ws_root) or not target.is_dir():
        raise HTTPException(404, "Project not found")
    data = await asyncio.get_running_loop().run_in_executor(None, _build_project_zip, target)
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slug}.zip"'},
    )


@app.get("/v1/company/summary")
async def company_summary(request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    tasks = await store.list_tasks(user, parent_only=True, limit=20) if hasattr(store, "list_tasks") else []
    approvals = await store.list_approvals(user, status="pending") if hasattr(store, "list_approvals") else []
    reports = await store.list_work_reports(user, limit=15) if hasattr(store, "list_work_reports") else []
    escalations = await store.list_escalations(user, limit=15) if hasattr(store, "list_escalations") else []
    previews = await store.list_previews(user_id=user) if hasattr(store, "list_previews") else []
    calls = await store.list_callbacks(user, limit=15) if hasattr(store, "list_callbacks") else []
    pa_notes = await store.list_memories(user, limit=20) if hasattr(store, "list_memories") else []
    return {
        "counts": {
            "active_tasks": sum(1 for t in tasks if t["status"] in ("queued", "running", "waiting_approval")),
            "completed_tasks": sum(1 for t in tasks if t["status"] == "done"),
            "pending_approvals": len(approvals),
            "active_previews": sum(1 for p in previews if p["status"] == "active"),
            "reports": len(reports),
            "escalations": len(escalations),
        },
        "tasks": tasks,
        "pending_approvals": approvals,
        "reports": reports,
        "escalations": escalations,
        "previews": previews,
        "calls": calls,
        "pa_notes": [m for m in pa_notes if m.get("kind") == "pa_note"][:10],
    }


async def _serve_preview(slug: str, asset_path: str, request: Request):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", slug):
        raise HTTPException(404, "Preview not found")
    store = request.app.state.store
    if not hasattr(store, "get_preview"):
        raise HTTPException(404, "Preview registry unavailable")
    prev = await store.get_preview(slug)
    if not prev or prev["status"] != "active":
        raise HTTPException(404, "Preview not active")

    tok_hash = prev.get("access_token_sha256") or ""
    supplied = request.query_params.get("t") or request.cookies.get(f"preview_tok_{slug}") or ""
    set_cookie = False
    if tok_hash:
        if not supplied:
            raise HTTPException(403, "Preview token required")
        sup_hash = hashlib.sha256(supplied.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(sup_hash.encode("utf-8"), tok_hash.encode("utf-8")):
            raise HTTPException(403, "Invalid preview token")
        set_cookie = bool(request.query_params.get("t"))

    if prev["mode"] == "static":
        ws_root = settings.workspaces_root.resolve()
        base = (ws_root / prev["entry_dir"]).resolve()
        if not base.is_relative_to(ws_root):
            raise HTTPException(403, "Invalid preview directory")
        rel = (asset_path or "index.html").lstrip("/") or "index.html"
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            target = (base / "index.html").resolve()
        if not target.is_file():
            raise HTTPException(404, "Asset not found")
        mime, _ = mimetypes.guess_type(str(target))
        resp = FileResponse(target, media_type=mime or "application/octet-stream")
    else:
        port = prev.get("port")
        if not port:
            raise HTTPException(502, "Preview port missing")
        upstream = f"http://127.0.0.1:{int(port)}/{asset_path.lstrip('/')}"
        if request.url.query:
            upstream += f"?{request.url.query}"
        async with httpx.AsyncClient(timeout=15.0) as client:
            up = await client.request(
                request.method,
                upstream,
                content=await request.body(),
                headers={k: v for k, v in request.headers.items() if k.lower() not in ("host", "cookie", "authorization")},
            )
        resp = Response(content=up.content, status_code=up.status_code, media_type=up.headers.get("content-type"))

    if set_cookie:
        resp.set_cookie(
            key=f"preview_tok_{slug}",
            value=supplied,
            httponly=True,
            secure=True,
            samesite="lax",
            path=f"/apps/{slug}",
            max_age=3600 * 12,
        )
    return resp


@app.api_route("/apps/{slug}", methods=["GET", "POST"], include_in_schema=False)
async def preview_root_no_slash(slug: str, request: Request):
    return await _serve_preview(slug, "index.html", request)


@app.api_route("/apps/{slug}/", methods=["GET", "POST"], include_in_schema=False)
async def preview_root(slug: str, request: Request):
    return await _serve_preview(slug, "index.html", request)


@app.api_route("/apps/{slug}/{asset_path:path}", methods=["GET", "POST"], include_in_schema=False)
async def preview_asset(slug: str, asset_path: str, request: Request):
    return await _serve_preview(slug, asset_path, request)


@app.post("/v1/memories", status_code=201)
async def create_memory(body: MemoryCreateIn, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "upsert_memory"):
        raise HTTPException(501, "Memories require STORAGE_BACKEND=postgres")
    mid = await store.upsert_memory(
        user_id=user,
        project_key=body.project_key,
        kind=body.kind,
        title=body.title,
        content=body.content,
        pinned=body.pinned,
    )
    return {"id": mid}


# --- Phase D endpoints: LiveKit call token, state, hangup, webhook -----------
def _require_livekit():
    if not settings.livekit_api_key or not settings.livekit_api_secret:
        raise HTTPException(503, "LiveKit is not configured")


@app.post("/v1/calls/token")
async def create_call_token(body: CallTokenIn, request: Request, user: str = Depends(current_user)):
    _require_livekit()
    import uuid
    from datetime import timedelta

    from livekit.api import AccessToken, CreateRoomRequest, LiveKitAPI, VideoGrants

    from .voice.protocol import CALL_JOIN_STREAM_KEY

    call_id = f"call_{uuid.uuid4().hex[:16]}"
    room_name = body.room_name or f"call-{uuid.uuid4().hex[:12]}"
    session_id = body.session_id or call_id

    if hasattr(request.app.state.store, "load_session"):
        existing = await request.app.state.store.load_session(user, session_id)
        if existing is None:
            await request.app.state.store.save_session(user, session_id, request.app.state.store.empty_state())

    # Create room best-effort (LiveKit also auto-creates on join).
    try:
        lk = LiveKitAPI(settings.livekit_url, settings.livekit_api_key, settings.livekit_api_secret)
        try:
            await lk.room.create_room(CreateRoomRequest(name=room_name, empty_timeout=120, max_participants=4))
        finally:
            await lk.aclose()
    except Exception as exc:
        log.warning("LiveKit room pre-create warning: %s", type(exc).__name__)

    token = (
        AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
        .with_identity(f"mobile-{user}")
        .with_name(user)
        .with_ttl(timedelta(minutes=15))
        .with_grants(
            VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .to_jwt()
    )

    greeting = (body.greeting_text or "").strip() or "Hi Boss, what should I assign to the team or check for you today?"
    if request.app.state.hot_state is not None:
        await request.app.state.hot_state.set_call_state(
            call_id,
            {"room": room_name, "user_id": user, "session_id": session_id, "state": "ringing", "turn_epoch": 0},
        )
        await request.app.state.hot_state.client.xadd(
            CALL_JOIN_STREAM_KEY,
            {
                "call_id": call_id,
                "room_name": room_name,
                "user_id": user,
                "session_id": session_id,
                "greeting_text": greeting,
            },
            maxlen=500,
            approximate=True,
        )

    if hasattr(request.app.state.store, "log_callback"):
        await request.app.state.store.log_callback(
            call_id=call_id,
            user_id=user,
            direction="inbound",
            reason="user_call",
            room_name=room_name,
            push_channel="none",
        )

    return {
        "call_id": call_id,
        "room": room_name,
        "session_id": session_id,
        "url": settings.livekit_public_url,
        "token": token,
        "ice_servers": [
            {"urls": [f"stun:{settings.turn_domain}:3478"]},
            {"urls": [f"turns:{settings.turn_domain}:5349?transport=tcp"]},
        ],
    }


@app.get("/v1/calls/{call_id}")
async def get_call(call_id: str, request: Request, user: str = Depends(current_user)):
    if request.app.state.hot_state is None:
        raise HTTPException(503, "Redis hot state unavailable")
    state = await request.app.state.hot_state.get_call_state(call_id)
    if not state or state.get("user_id") != user:
        raise HTTPException(404, "No such call")
    turns = await request.app.state.hot_state.get_turns(call_id)
    return {"call_id": call_id, "state": state, "turns": turns}


@app.post("/v1/calls/{call_id}/hangup")
async def hangup_call(call_id: str, request: Request, user: str = Depends(current_user)):
    _require_livekit()
    if request.app.state.hot_state is None:
        raise HTTPException(503, "Redis hot state unavailable")
    state = await request.app.state.hot_state.get_call_state(call_id)
    if not state or state.get("user_id") != user:
        raise HTTPException(404, "No such call")
    room_name = state.get("room", "")
    if room_name:
        from livekit.api import DeleteRoomRequest, LiveKitAPI

        lk = LiveKitAPI(settings.livekit_url, settings.livekit_api_key, settings.livekit_api_secret)
        try:
            await lk.room.delete_room(DeleteRoomRequest(room=room_name))
        except Exception as exc:
            log.debug("delete_room ignored: %s", type(exc).__name__)
        finally:
            await lk.aclose()
    await request.app.state.hot_state.set_call_state(call_id, {"state": "ended"})
    return {"call_id": call_id, "status": "ended"}


# --- Phase E endpoints: Android FCM devices & autonomous call answer/decline -
@app.post("/v1/devices/push-token")
async def register_push_token(body: PushTokenIn, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "upsert_device_token"):
        raise HTTPException(501, "Device tokens require STORAGE_BACKEND=postgres")
    return await store.upsert_device_token(
        user_id=user,
        device_id=body.device_id,
        platform=body.platform,
        push_token=body.push_token,
        device_label=body.device_label,
    )


@app.get("/v1/devices")
async def list_devices(request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "list_devices"):
        raise HTTPException(501, "Device tokens require STORAGE_BACKEND=postgres")
    return await store.list_devices(user)


@app.delete("/v1/devices/{device_id}", status_code=204)
async def revoke_device(device_id: str, request: Request, user: str = Depends(current_user)):
    store = request.app.state.store
    if not hasattr(store, "revoke_device"):
        raise HTTPException(501, "Device tokens require STORAGE_BACKEND=postgres")
    await store.revoke_device(user, device_id)


@app.post("/v1/devices/heartbeat")
async def device_heartbeat(request: Request, user: str = Depends(current_user)):
    if request.app.state.hot_state is None:
        raise HTTPException(503, "Redis hot state unavailable")
    await request.app.state.hot_state.set_mobile_presence(user, "foreground")
    return {"ok": True}


@app.post("/v1/calls/{call_id}/answer")
async def answer_call_endpoint(call_id: str, request: Request, user: str = Depends(current_user)):
    _require_livekit()
    import time
    from datetime import timedelta

    from livekit.api import AccessToken, VideoGrants

    if request.app.state.hot_state is None:
        raise HTTPException(503, "Redis hot state unavailable")
    hs = request.app.state.hot_state
    store = request.app.state.store
    state = await hs.get_call_state(call_id)
    if not state or state.get("user_id") != user:
        raise HTTPException(404, "No such call")

    expires_raw = state.get("expires_at")
    if expires_raw and time.time() > float(expires_raw):
        await hs.transition_call_state(call_id, ("ringing", "joined"), "timeout")
        if hasattr(store, "mark_callback_timeout"):
            await store.mark_callback_timeout(call_id)
        raise HTTPException(410, "Call expired")

    # Atomic CAS prevents /answer, /decline, and ring-timeout reaper races.
    won = await hs.transition_call_state(call_id, ("ringing", "joined"), "answered")
    if not won:
        cur = state.get("state", "ended")
        raise HTTPException(410 if cur == "timeout" else 409, f"Call cannot be answered (state={cur})")

    if hasattr(store, "mark_callback_answered"):
        pg_won = await store.mark_callback_answered(user, call_id)
        if not pg_won:
            raise HTTPException(409, "Call state already finalized")

    await hs.client.zrem("callbacks:ringing_deadlines", call_id)
    turn_epoch = await hs.bump_epoch_and_mark_barge_in(call_id, "answer")
    room_name = state["room"]
    session_id = state.get("session_id") or call_id
    token = (
        AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
        .with_identity(f"mobile-{user}")
        .with_name(user)
        .with_ttl(timedelta(minutes=15))
        .with_grants(
            VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .to_jwt()
    )
    return {
        "call_id": call_id,
        "room": room_name,
        "session_id": session_id,
        "url": settings.livekit_public_url,
        "token": token,
        "turn_epoch": turn_epoch,
        "reason": state.get("reason", ""),
        "summary": state.get("summary", ""),
        "preview_url": state.get("preview_url", ""),
        "ice_servers": [
            {"urls": [f"stun:{settings.turn_domain}:3478"]},
            {"urls": [f"turns:{settings.turn_domain}:5349?transport=tcp"]},
        ],
    }


@app.post("/v1/calls/{call_id}/decline")
async def decline_call_endpoint(call_id: str, body: CallDeclineIn, request: Request, user: str = Depends(current_user)):
    _require_livekit()
    if request.app.state.hot_state is None:
        raise HTTPException(503, "Redis hot state unavailable")
    hs = request.app.state.hot_state
    store = request.app.state.store
    state = await hs.get_call_state(call_id)
    if not state or state.get("user_id") != user:
        raise HTTPException(404, "No such call")

    won = await hs.transition_call_state(call_id, ("ringing", "joined"), "declined")
    if not won:
        cur = state.get("state", "ended")
        raise HTTPException(410 if cur == "timeout" else 409, f"Call cannot be declined (state={cur})")

    if hasattr(store, "mark_callback_declined"):
        await store.mark_callback_declined(user, call_id, reason=body.reason)
    await hs.client.zrem("callbacks:ringing_deadlines", call_id)

    room_name = state.get("room", "")
    if room_name:
        from livekit.api import DeleteRoomRequest, LiveKitAPI

        lk = LiveKitAPI(settings.livekit_url, settings.livekit_api_key, settings.livekit_api_secret)
        try:
            await lk.room.delete_room(DeleteRoomRequest(room=room_name))
        except Exception as exc:
            log.debug("delete_room on decline ignored: %s", type(exc).__name__)
        finally:
            await lk.aclose()
    return {"call_id": call_id, "status": "declined"}


@app.post("/v1/webhooks/livekit")
async def livekit_webhook(request: Request):
    _require_livekit()
    from livekit.api import TokenVerifier, WebhookReceiver

    auth_header = request.headers.get("authorization", "")
    raw_body = (await request.body()).decode("utf-8")
    try:
        receiver = WebhookReceiver(TokenVerifier(settings.livekit_api_key, settings.livekit_api_secret))
        event = receiver.receive(raw_body, auth_header)
    except Exception as exc:
        raise HTTPException(401, f"Invalid LiveKit webhook signature: {type(exc).__name__}")

    ev_name = getattr(event, "event", "")
    room_name = getattr(getattr(event, "room", None), "name", "")
    participant_id = getattr(getattr(event, "participant", None), "identity", "")
    if room_name and hasattr(request.app.state.store, "_pool") and request.app.state.store._pool is not None:
        try:
            async with request.app.state.store._pool.connection() as conn:
                async with conn.cursor() as cur:
                    if ev_name == "participant_joined" and participant_id.startswith("mobile-"):
                        await cur.execute(
                            "UPDATE callback_audit_logs SET answered_at = COALESCE(answered_at, NOW()), outcome = 'answered' WHERE room_name = %s",
                            (room_name,),
                        )
                    elif ev_name == "room_finished":
                        await cur.execute(
                            """
                            UPDATE callback_audit_logs
                            SET ended_at = COALESCE(ended_at, NOW()),
                                outcome = CASE WHEN outcome IN ('initiated','answered') THEN 'completed' ELSE outcome END
                            WHERE room_name = %s
                            """,
                            (room_name,),
                        )
        except Exception as exc:
            log.warning("Webhook DB update failed: %s", type(exc).__name__)
    return {"ok": True, "event": ev_name}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/health/ready")
async def health_ready(request: Request):
    checks: dict[str, bool] = {}
    if settings.storage_backend == "postgres":
        checks["postgres"] = await request.app.state.store.ping()
    else:
        checks["sqlite"] = await request.app.state.store.ping()
    if request.app.state.hot_state is not None:
        checks["redis"] = await request.app.state.hot_state.ping()
        try:
            checks["orchestrator"] = bool(await request.app.state.hot_state.client.exists("presence:orchestrator"))
        except Exception:
            checks["orchestrator"] = False
        if settings.livekit_api_key:
            try:
                checks["voice_worker"] = bool(await request.app.state.hot_state.client.exists("presence:voice_worker"))
            except Exception:
                checks["voice_worker"] = False
            try:
                checks["callback_dispatcher"] = bool(
                    await request.app.state.hot_state.client.exists("presence:callback_dispatcher")
                )
            except Exception:
                checks["callback_dispatcher"] = False
    if settings.livekit_api_key:
        lk_url = settings.livekit_url.rstrip("/").replace("ws://", "http://").replace("wss://", "https://") + "/"
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                r = await client.get(lk_url)
                checks["livekit"] = r.status_code == 200
        except httpx.HTTPError:
            checks["livekit"] = False
    ping_url = settings.llm_base_url.rstrip("/").removesuffix("/v1") + "/api/ping"
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(ping_url)
            checks["freellmapi"] = r.status_code == 200
    except httpx.HTTPError:
        checks["freellmapi"] = False
    ok = all(checks.values())
    return JSONResponse(status_code=200 if ok else 503, content={"ok": ok, **checks})


@app.get("/", include_in_schema=False)
async def test_page():
    return FileResponse(ROOT / "web" / "index.html")
