"""The agent's own HTTP API, for web apps, Android apps or anything else."""
import asyncio
import hmac
import inspect
import json
import logging
from collections import defaultdict
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import ROOT, load_apps, load_settings
from .hot_state import HotState
from .hub import ToolHub
from .llm import LLM
from .loop import Agent, add_user_message, answer_call, unanswered_calls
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
    app.state.store = build_store(settings)
    await app.state.store.start()
    app.state.hot_state = None
    if settings.redis_url:
        hot = HotState(settings.redis_url)
        await hot.start()
        app.state.hot_state = hot
    app.state.hub = ToolHub(load_apps(settings.apps_file))
    app.state.llm = LLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    app.state.agent = Agent(settings, app.state.store, app.state.hub, app.state.llm)
    app.state.locks = defaultdict(asyncio.Lock)  # one run at a time per session
    app.state.tasks = set()
    await app.state.hub.start()
    yield
    await asyncio.gather(*app.state.tasks, return_exceptions=True)
    await app.state.hub.stop()
    await app.state.llm.close()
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


class CredentialsIn(BaseModel):
    values: dict[str, str]


class ApprovalIn(BaseModel):
    approve: bool


# --- running the agent -------------------------------------------------------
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


# --- endpoints ---------------------------------------------------------------
@app.post("/v1/chat")
async def chat(body: ChatIn, request: Request, stream: bool = False, user: str = Depends(current_user)):
    session_id = body.session_id or Store.new_session_id()
    return await run_agent(
        request,
        user,
        session_id,
        lambda state: add_user_message(state, body.message),
        stream,
        create=body.session_id is None,
        user_message=body.message,
    )


@app.post("/v1/sessions/{session_id}/credentials")
async def give_credentials(session_id: str, body: CredentialsIn, request: Request,
                           stream: bool = False, user: str = Depends(current_user)):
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
