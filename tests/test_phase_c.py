"""Phase C verification tests (zero free-LLM quota consumed).

Offline checks run anywhere; live Postgres/LangGraph/MCP-subprocess checks run automatically
on the VM when POSTGRES_DSN, REDIS_URL, and mcp/langgraph are installed.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mcp_servers"))

from agent.llm import LLM  # noqa: E402
from agent.memory import (  # noqa: E402
    CONTEXT_FLOOR_TOKENS,
    MemoryInjector,
    budget_for_mode,
    estimate_tokens,
)
from agent.observability import _NoiseFilterSpanProcessor  # noqa: E402


def ok(label: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    print(f"PASS {label}")


class _MockGateway:
    """In-process httpx.MockTransport simulating freellmapi headers, 429s, 503s, and SSE."""

    def __init__(self, handler):
        self.seen: list[dict] = []
        self._handler = handler

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._dispatch)

    async def _dispatch(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        self.seen.append({"headers": dict(request.headers), "body": body})
        return await self._handler(request, body, len(self.seen))


async def test_llm_routing_fallback_and_streaming() -> None:
    # 1. Role routing + X-Session-Id scoping
    async def route_handler(req, body, idx):
        return httpx.Response(
            200,
            headers={
                "X-Routed-Via": f"mock/{body['model']}",
                "X-FreeLLM-Routing-Strategy": body["model"],
                "X-Request-ID": f"req_{idx}",
            },
            json={
                "choices": [{"message": {"role": "assistant", "content": f"ok:{body['model']}"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            },
        )

    gw = _MockGateway(route_handler)
    llm = LLM("http://mock/v1", "k", "auto:smart", retries_per_tier=1, backoff_base_sec=0.01)
    llm._http = httpx.AsyncClient(base_url="http://mock/v1/", transport=gw.transport())
    try:
        r_voice = await llm.chat_routed([{"role": "user", "content": "status?"}], [], "sess1", role="voice_concierge")
        r_coder = await llm.chat_routed([{"role": "user", "content": "fix bug"}], [], "sess1", role="coder")
        r_sum = await llm.chat_routed([{"role": "user", "content": "summarize"}], [], "sess1", role="summarizer")

        ok("voice routes to auto:fast", r_voice.model_requested == "auto:fast", r_voice.model_requested)
        ok("coder routes to auto:smart", r_coder.model_requested == "auto:smart", r_coder.model_requested)
        ok("summarizer routes to auto:reliable", r_sum.model_requested == "auto:reliable", r_sum.model_requested)
        ok("voice X-Session-Id scoped", gw.seen[0]["headers"]["x-session-id"] == "sess1:voice_concierge", gw.seen[0]["headers"])
        ok("coder X-Session-Id scoped", gw.seen[1]["headers"]["x-session-id"] == "sess1:coder", gw.seen[1]["headers"])
        ok("captures X-Routed-Via", r_voice.routed_via == "mock/auto:fast", r_voice.routed_via)
        ok("captures usage tokens", r_voice.usage.get("total_tokens") == 16, r_voice.usage)
    finally:
        await llm.close()

    # 2. Retry on 429 (with Retry-After) + fallback on 503
    async def fallback_handler(req, body, idx):
        model = body["model"]
        if model == "auto:smart" and idx == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
        if model == "auto:smart":
            return httpx.Response(503, text="provider down")
        if model == "auto:reliable":
            return httpx.Response(503, text="still down")
        return httpx.Response(
            200,
            headers={"X-Routed-Via": f"fallback/{model}"},
            json={"choices": [{"message": {"role": "assistant", "content": "recovered"}}], "usage": {"total_tokens": 9}},
        )

    gw2 = _MockGateway(fallback_handler)
    llm2 = LLM("http://mock/v1", "k", "auto:smart", retries_per_tier=1, backoff_base_sec=0.01)
    llm2._http = httpx.AsyncClient(base_url="http://mock/v1/", transport=gw2.transport())
    try:
        res = await llm2.chat_routed([{"role": "user", "content": "plan"}], [], "s2", role="architect")
        ok("tier fallback reached auto:balanced", res.model_requested == "auto:balanced", res.model_requested)
        ok("fallback_tier == 2", res.fallback_tier == 2, res.fallback_tier)
        ok("retry_count >= 2", res.retry_count >= 2, res.retry_count)
        ok("recovered reply content", res.message["content"] == "recovered")
    finally:
        await llm2.close()

    # 3. SSE streaming + tool call accumulation + cancel
    async def sse_handler(req, body, idx):
        chunks = [
            'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"owner."}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"list_","arguments":"{\\"a\\":"}}]}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"tasks","arguments":"1}"}}]}}]}\n\n',
            'data: {"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "X-Routed-Via": "sse/auto:fast"},
            text="".join(chunks),
        )

    gw3 = _MockGateway(sse_handler)
    llm3 = LLM("http://mock/v1", "k", "auto:smart", retries_per_tier=0, backoff_base_sec=0.01)
    llm3._http = httpx.AsyncClient(base_url="http://mock/v1/", transport=gw3.transport())
    try:
        deltas = []
        done = None
        async for ev in llm3.stream_chat([{"role": "user", "content": "hi"}], [], "s3", role="voice_concierge"):
            if ev["type"] == "delta":
                deltas.append(ev["text"])
            elif ev["type"] == "done":
                done = ev["result"]
        ok("stream emits incremental deltas", deltas == ["Hello ", "owner."], deltas)
        ok("stream accumulates tool call", done.message["tool_calls"][0]["function"] == {"name": "list_tasks", "arguments": '{"a":1}'}, done.message)
        ok("stream captures usage", done.usage.get("total_tokens") == 8, done.usage)
        ok("stream captures X-Routed-Via", done.routed_via == "sse/auto:fast", done.routed_via)
        ok("stream requested include_usage", gw3.seen[0]["body"].get("stream_options") == {"include_usage": True}, gw3.seen[0]["body"])
    finally:
        await llm3.close()

    # 4. Voice timeout skips retry on stalled tier and immediately falls back (+ 404 falls back)
    async def timeout_fallback_handler(req, body, idx):
        model = body["model"]
        if model == "mistral-test":
            raise httpx.ReadTimeout("stalled")
        if model == "auto:balanced":
            return httpx.Response(404, text="model not found")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "X-Routed-Via": f"ok/{model}"},
            text='data: {"choices":[{"delta":{"content":"Hi there."}}]}\n\ndata: [DONE]\n\n',
        )

    gw4 = _MockGateway(timeout_fallback_handler)
    llm4 = LLM("http://mock/v1", "k", "auto:smart", model_fast="mistral-test", retries_per_tier=2, backoff_base_sec=0.01, voice_timeout=1.5)
    llm4._http = httpx.AsyncClient(base_url="http://mock/v1/", transport=gw4.transport())
    try:
        deltas = []
        done = None
        async for ev in llm4.stream_chat([{"role": "user", "content": "hi"}], [], "s4", role="voice_concierge"):
            if ev["type"] == "delta":
                deltas.append(ev["text"])
            elif ev["type"] == "done":
                done = ev["result"]
        seen_models = [s["body"]["model"] for s in gw4.seen]
        ok("voice timeout skips retry and falls back", seen_models == ["mistral-test", "auto:balanced", "auto:reliable"], seen_models)
        ok("voice fallback produced reply", deltas == ["Hi there."] and done.fallback_tier == 2 and done.retry_count == 0, (deltas, done))
    finally:
        await llm4.close()


async def test_memory_budget() -> None:
    class FakeStore:
        async def load_memory_snapshot(self, **kwargs):
            return {
                "pinned": [{"id": "m1", "kind": "invariant", "title": "ARM64", "content": "X" * 4000}],
                "briefs": [{"id": "m2", "kind": "brief", "title": "Brief", "content": "B" * 8000}],
                "pending_approvals": [{"id": "ap_1", "app": "git", "tool": "push_branch", "status": "pending"}],
                "tasks": [{"id": "t_1", "title": "Refactor auth", "owner_role": "coder", "status": "blocked", "depends_on": [], "branch": "feat/auth", "blocker_reason": "need token"}],
                "summary": "S" * 6000,
                "fts_hits": [{"id": "m1", "kind": "invariant", "title": "Dup", "content": "dup"}, {"id": "m3", "kind": "decision", "title": "Use Piper", "content": "D" * 4000}],
            }

    settings = SimpleNamespace(
        context_budget_voice=2200,
        context_budget_work=5500,
        history_budget_voice=2000,
        history_budget_work=6500,
    )
    injector = MemoryInjector(settings)
    big_history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i} " + ("z" * 400)} for i in range(100)]

    v_ctx = await injector.build(FakeStore(), user_id="u", session_id="s", project_key="p", query="piper", mode="voice", messages=big_history)
    w_ctx = await injector.build(FakeStore(), user_id="u", session_id="s", project_key="p", query="piper", mode="work", messages=big_history)

    ok("voice budget ceiling < 26214", budget_for_mode(settings, "voice").ceiling_tokens < CONTEXT_FLOOR_TOKENS)
    ok("work budget ceiling < 26214", budget_for_mode(settings, "work").ceiling_tokens < CONTEXT_FLOOR_TOKENS)
    ok("voice context trimmed within budget", v_ctx.context_tokens <= 2200 and v_ctx.truncated, v_ctx.context_tokens)
    ok("voice history trimmed within budget", v_ctx.history_tokens <= 2000 and v_ctx.history[0]["role"] == "user", v_ctx.history_tokens)
    ok("work context trimmed within budget", w_ctx.context_tokens <= 5500 and w_ctx.truncated, w_ctx.context_tokens)
    ok("work history trimmed within budget", w_ctx.history_tokens <= 6500 and w_ctx.history[0]["role"] == "user", w_ctx.history_tokens)
    ok("truncation marker present", "[truncated]" in v_ctx.context_text and "[truncated]" in w_ctx.context_text)
    ok("estimate_tokens sanity", estimate_tokens("hello world") >= 3)


def test_tool_name_hashing() -> None:
    try:
        from agent.hub import MAX_OPENAI_TOOL_NAME, make_tool_name
    except ImportError as exc:
        print(f"SKIP tool name hashing test ({exc})")
        return
    short = make_tool_name("fs", "read_file")
    ok("short tool name kept verbatim", short == "fs__read_file", short)
    long_a = make_tool_name("very_long_github_enterprise", "perform_extremely_verbose_repository_branch_protection_update_v1")
    long_b = make_tool_name("very_long_github_enterprise", "perform_extremely_verbose_repository_branch_protection_update_v2")
    ok("long names <= 64 chars", len(long_a) <= MAX_OPENAI_TOOL_NAME and len(long_b) <= MAX_OPENAI_TOOL_NAME, (len(long_a), len(long_b)))
    ok("long names collision-free", long_a != long_b, (long_a, long_b))


def test_noise_filter_span_processor() -> None:
    exported = []

    class DummyDownstream:
        def on_start(self, span, parent_context=None):
            pass

        def on_end(self, span):
            exported.append(span.name)

        def shutdown(self):
            pass

        def force_flush(self, timeout_millis=30000):
            return True

    def fake_span(name: str, tid: int, attrs=None):
        return SimpleNamespace(
            name=name,
            attributes=attrs or {},
            get_span_context=lambda: SimpleNamespace(trace_id=tid),
        )

    proc = _NoiseFilterSpanProcessor(DummyDownstream())
    # Health trace root + children must be dropped
    h_root = fake_span("GET /health", 101, {"http.route": "/health"})
    h_child = fake_span("fastapi.endpoint", 101)
    r_root = fake_span("GET /health/ready", 102, {"http.route": "/health/ready"})
    r_child = fake_span("fastapi.serialization", 102)
    # Normal chat trace must pass through
    c_root = fake_span("POST /v1/chat", 201, {"http.route": "/v1/chat"})
    c_child = fake_span("freellmapi.chat", 201)
    for sp in (h_root, h_child, r_root, r_child, c_root, c_child):
        proc.on_start(sp)
    for sp in (h_child, h_root, r_child, r_root, c_child, c_root):
        proc.on_end(sp)
    ok("health root & children suppressed", exported == ["freellmapi.chat", "POST /v1/chat"], exported)


def test_mcp_jails() -> None:
    try:
        import filesystem_scoped as fs_mod
        import git_github as git_mod
        import build_runner as build_mod
    except ImportError as exc:
        print(f"SKIP MCP jail direct import tests ({exc})")
        return

    tmp = Path(tempfile.mkdtemp()).resolve()
    outside = Path(tempfile.mkdtemp()).resolve()
    (outside / "secret.txt").write_text("nope", encoding="utf-8")
    os.environ["WORKSPACES_ROOT"] = str(tmp)

    def must_fail(label: str, fn):
        try:
            fn()
        except Exception:
            ok(label, True)
            return
        raise AssertionError(f"FAIL {label}: expected exception")

    must_fail("fs rejects ../ traversal", lambda: fs_mod.read_file("../outside.txt"))
    must_fail("fs rejects absolute path outside root", lambda: fs_mod.read_file(str(outside / "secret.txt")))
    must_fail("fs rejects .env", lambda: fs_mod.write_file("repo/.env", "SECRET=1"))
    must_fail("fs rejects *.key", lambda: fs_mod.write_file("repo/priv.key", "KEY"))
    must_fail("fs rejects /home/ubuntu/GeoGuide", lambda: fs_mod.list_dir("/home/ubuntu/GeoGuide"))

    repo = tmp / "sample"
    repo.mkdir()
    ok("fs writes inside workspace", fs_mod.write_file("sample/app.py", "print('hi')\n")["ok"] is True)
    ok("fs reads inside workspace", "print('hi')" in fs_mod.read_file("sample/app.py"))

    # Symlink escape check (if OS allows symlink creation)
    sym = repo / "escape.txt"
    try:
        sym.symlink_to(outside / "secret.txt")
        must_fail("fs rejects escaping symlink", lambda: fs_mod.read_file("sample/escape.txt"))
    except OSError:
        print("SKIP symlink escape test (OS disallowed symlink)")

    # git jail: blocks staging .env
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, capture_output=True, check=True)
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    must_fail("git blocks staging .env", lambda: git_mod.commit_changes("sample", "bad", [".env"]))
    must_fail("git blocks auto-staging .env", lambda: git_mod.commit_changes("sample", "bad"))
    (repo / ".env").unlink()

    # build_runner jail: blocks non-allowlisted command, runs allowlisted + tail cap
    must_fail("build rejects non-allowlisted rm", lambda: build_mod.run_allowlisted("sample", "rm -rf /"))
    res = build_mod.run_allowlisted("sample", "python -m py_compile app.py")
    ok("build runs allowlisted py_compile", res["ok"] is True and res["exit_code"] == 0, res)
    ok("build tail cap keeps end of output", build_mod._tail_cap("A" * 8000 + "TAIL_END").endswith("TAIL_END"))

    # postgres_tools blocks protected tables and mutations
    try:
        import postgres_tools as pg_mod

        must_fail("pg rejects credentials table", lambda: pg_mod.query_readonly("SELECT * FROM credentials"))
        must_fail("pg rejects DELETE mutation", lambda: pg_mod.query_readonly("DELETE FROM tasks"))
        must_fail("pg rejects execute_write when disabled", lambda: pg_mod.execute_write("UPDATE tasks SET status='done'"))
    except ImportError:
        print("SKIP pg MCP direct import test (psycopg not installed)")


async def test_live_langgraph_restart_survival() -> None:
    dsn = os.environ.get("POSTGRES_DSN", "").strip()
    vault_key = os.environ.get("VAULT_KEY", "").strip()
    if not dsn or not vault_key:
        print("SKIP live LangGraph checkpoint restart test (POSTGRES_DSN not set)")
        return
    try:
        from langgraph.types import Command
        from agent.config import AppConfig, load_settings
        from agent.graph import GraphDeps, build_company_graph, open_postgres_checkpointer
        from agent.hub import ToolHub
        from agent.store import PostgresStore
    except ImportError as exc:
        print(f"SKIP live LangGraph test ({exc})")
        return

    from agent.graph.supervisor import parse_supervisor_decision

    ok("supervisor parses fenced JSON", parse_supervisor_decision('```json\n{"next":"coder","reason":"impl"}\n```')["next"] == "coder")
    ok("supervisor safely handles non-JSON", parse_supervisor_decision("plain answer")["next"] == "done")

    settings = load_settings()
    settings.max_graph_steps = 10
    store = PostgresStore(dsn, vault_key)
    await store.start()

    # Use a fake hub connection simulating a destructive tool call without touching real files.
    class FakeTool:
        def __init__(self):
            self.name = "delete_file"
            self.description = "Delete a file"
            self.input_schema = {"type": "object", "properties": {"path": {"type": "string"}}}
            self.annotations = SimpleNamespace(destructive_hint=True)

    class FakeConn:
        def __init__(self):
            self.config = AppConfig(name="fs", description="fs", confirm=["delete_*"])
            self.tools = {"delete_file": FakeTool()}
            self.calls = 0

        def needs_confirmation(self, tool):
            return True

        def needs_auth(self, tool):
            return False

        async def call(self, tool, args, creds, **kwargs):
            self.calls += 1
            return False, f"deleted {args.get('path')}"

    fake_conn = FakeConn()
    hub = ToolHub({})
    hub.apps["fs"] = fake_conn
    hub._rebuild_tool_map()

    call_seq = {"n": 0}

    async def graph_handler(req, body, idx):
        call_seq["n"] += 1
        sys_txt = body["messages"][0]["content"]
        if "Engineering Manager" in sys_txt:
            if "Latest worker handoff: qa_reviewer:" in sys_txt or "Deletion complete" in body["messages"][-1]["content"]:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": '{"next":"done","reply":"All done","reason":"finished","callback_urgency":"none"}'}}]})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": '{"next":"coder","reason":"delete old temp file"}'}}]})
        if "Senior Software Engineer" in sys_txt:
            if any(m.get("role") == "tool" for m in body["messages"]):
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Deletion complete"}}]})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "tc_del_1", "type": "function", "function": {"name": "fs__delete_file", "arguments": '{"path":"sample/tmp.txt"}'}}]}}]})
        if "QA & Code Reviewer" in sys_txt:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "QA_PASS"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    gw = _MockGateway(graph_handler)
    llm = LLM("http://mock/v1", "k", "auto:smart", retries_per_tier=0, backoff_base_sec=0.01)
    llm._http = httpx.AsyncClient(base_url="http://mock/v1/", transport=gw.transport())
    mem = MemoryInjector(settings)

    uid = f"__lg_{uuid.uuid4().hex[:6]}"
    sid = f"sess_{uuid.uuid4().hex[:10]}"
    await store.save_session(uid, sid, store.empty_state())
    tid = await store.create_task(user_id=uid, title="Clean temp file", session_id=sid)

    cp1 = cp2 = None
    try:
        # Phase 1: run until interrupt()
        cp1, ck1 = await open_postgres_checkpointer(dsn)
        g1 = build_company_graph(GraphDeps(settings, store, hub, llm, mem, None), checkpointer=ck1)
        cfg = {"configurable": {"thread_id": sid}}
        await g1.ainvoke(
            {
                "session_id": sid,
                "user_id": uid,
                "project_key": "global",
                "channel": "task_queue",
                "messages": [{"role": "user", "content": "delete tmp.txt"}],
                "active_task_id": tid,
                "task_goal": "Clean temp file",
                "qa_bounces": 0,
                "step_count": 0,
                "approved_call_ids": [],
                "events": [],
            },
            config=cfg,
        )
        snap1 = await g1.aget_state(cfg)
        ok("graph paused at approval_required interrupt", bool(snap1.interrupts) and snap1.interrupts[0].value["type"] == "approval_required", str(snap1.interrupts))
        ok("destructive tool NOT executed before approval", fake_conn.calls == 0)
        await cp1.close()
        cp1 = None

        # Phase 2: simulate full process restart with brand-new pool & graph instance
        cp2, ck2 = await open_postgres_checkpointer(dsn)
        g2 = build_company_graph(GraphDeps(settings, store, hub, llm, mem, None), checkpointer=ck2)
        out2 = await g2.ainvoke(Command(resume={"approve": True, "decided_via": "api"}), config=cfg)
        ok("destructive tool executed exactly once after restart+approve", fake_conn.calls == 1, str(fake_conn.calls))
        ok("graph completed cleanly after resume", out2.get("next_role") == "done", str(out2.get("next_role")))
    finally:
        if cp1 is not None:
            await cp1.close()
        if cp2 is not None:
            await cp2.close()
        async with store._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM tool_audit_logs WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM approvals WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM task_events WHERE task_id = %s", (tid,))
                await cur.execute("DELETE FROM tasks WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM sessions WHERE user_id = %s", (uid,))
        await llm.close()
        await store.close()


async def main() -> None:
    await test_llm_routing_fallback_and_streaming()
    await test_memory_budget()
    test_tool_name_hashing()
    test_noise_filter_span_processor()
    test_mcp_jails()
    await test_live_langgraph_restart_survival()
    print("\nAll Phase C tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
