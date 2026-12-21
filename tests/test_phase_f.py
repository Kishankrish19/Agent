"""Phase F verification tests (zero free-LLM quota consumed).

Offline checks run anywhere; live Postgres + pgvector + LangGraph hierarchy checks run
automatically on the VM when POSTGRES_DSN and VAULT_KEY are set.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import uuid
import zipfile
from io import BytesIO
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mcp_servers"))

from agent.embeddings import EMBEDDING_DIM, rrf_fuse, vector_literal  # noqa: E402
from agent.observability import start_detached_span  # noqa: E402
from agent.reports import write_report_markdown  # noqa: E402


def ok(label: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    print(f"PASS {label}")


async def test_detached_span_generator_exit() -> None:
    async def gen():
        with start_detached_span("test.gen", {"k": "v"}):
            yield 1
            yield 2

    g = gen()
    v = await g.__anext__()
    ok("detached span yielded first item", v == 1)
    await g.aclose()  # triggers GeneratorExit inside contextmanager
    ok("detached span closed cleanly on GeneratorExit", True)


def test_embeddings_helpers_and_rrf() -> None:
    vec = vector_literal([0.1, 0.25, -0.5])
    ok("vector_literal formats pgvector string", vec == "[0.100000,0.250000,-0.500000]", str(vec))
    ok("vector_literal returns None for empty", vector_literal(None) is None)
    fts = [{"id": "a", "title": "A"}, {"id": "b", "title": "B"}]
    vecs = [{"id": "b", "title": "B"}, {"id": "c", "title": "C"}]
    fused = rrf_fuse(fts, vecs, limit=3)
    ok("rrf boosts item appearing in both FTS and vector", fused[0]["id"] == "b", str(fused))
    ok("rrf returns deduplicated top results", [x["id"] for x in fused] == ["b", "a", "c"], str(fused))


def test_report_markdown_jail() -> None:
    tmp = Path(tempfile.mkdtemp()).resolve()
    rel = write_report_markdown(
        tmp,
        task_id="../../evil_task",
        agent_role="coder",
        stage="coding",
        verdict="DONE",
        title="Calculator Built",
        summary="Created index.html and app.js",
        details_md="- tests passed",
    )
    ok("report written inside _reports", rel is not None and rel.startswith("_reports/"), str(rel))
    target = (tmp / rel).resolve()
    ok("report stays jailed inside root", target.is_relative_to(tmp) and target.exists(), str(target))
    ok("report contains summary", "Created index.html" in target.read_text(encoding="utf-8"))


def test_zip_exclusions() -> None:
    os.environ.setdefault("AGENT_API_KEYS", "testkey:me")
    os.environ.setdefault("VAULT_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
    try:
        from agent.api import _build_project_zip, _sign_download_token
    except ImportError as exc:
        print(f"SKIP zip exclusion test ({exc})")
        return

    tmp = Path(tempfile.mkdtemp()).resolve()
    proj = tmp / "calc-app"
    proj.mkdir()
    (proj / "index.html").write_text("<h1>Calc</h1>", encoding="utf-8")
    (proj / ".env").write_text("SECRET=1", encoding="utf-8")
    (proj / ".env.example").write_text("SECRET=", encoding="utf-8")
    (proj / "priv.key").write_text("KEY", encoding="utf-8")
    (proj / ".git").mkdir()
    (proj / ".git" / "config").write_text("[core]", encoding="utf-8")
    (proj / "node_modules").mkdir()
    (proj / "node_modules" / "x.js").write_text("1", encoding="utf-8")

    raw = _build_project_zip(proj)
    with zipfile.ZipFile(BytesIO(raw), "r") as zf:
        names = set(zf.namelist())
    ok("zip includes index.html", "calc-app/index.html" in names, str(names))
    ok("zip includes .env.example", "calc-app/.env.example" in names, str(names))
    ok("zip excludes .env", "calc-app/.env" not in names, str(names))
    ok("zip excludes priv.key", "calc-app/priv.key" not in names, str(names))
    ok("zip excludes .git", not any("/.git/" in n for n in names), str(names))
    ok("zip excludes node_modules", not any("/node_modules/" in n for n in names), str(names))

    s1 = _sign_download_token("me", "calc-app", 1900000000)
    s2 = _sign_download_token("me", "other-app", 1900000000)
    ok("signed download token varies by slug", s1 != s2 and len(s1) == 32)


def test_ceo_json_parser() -> None:
    try:
        from agent.graph.ceo import _parse_json_obj
    except ImportError as exc:
        print(f"SKIP ceo JSON parser test ({exc})")
        return
    parsed = _parse_json_obj('```json\n{"repo_slug":"calc","needs_preview":true}\n```')
    ok("ceo parser handles fenced JSON", parsed is not None and parsed["repo_slug"] == "calc", str(parsed))
    ok("ceo parser handles invalid JSON safely", _parse_json_obj("just words") is None)


def test_mcp_git_and_preview_helpers() -> None:
    try:
        import git_github as git_mod
        import preview_host as prev_mod
    except ImportError as exc:
        print(f"SKIP MCP git/preview direct import ({exc})")
        return

    os.environ["GITHUB_REPO_PREFIX"] = "ai-"
    ok("git adds ai- prefix", git_mod._prefix_repo_name("calculator") == "ai-calculator")
    ok("git avoids duplicate ai- prefix", git_mod._prefix_repo_name("ai-calc") == "ai-calc")
    ok("preview rejects reserved port 8000", not prev_mod._port_free(8000))
    ok("preview rejects reserved port 5555", not prev_mod._port_free(5555))
    ok("preview rejects invalid slug", prev_mod._sanitize_slug("My Calc App!", "x") == "my-calc-app")


async def test_live_hierarchy_and_pgvector() -> None:
    dsn = os.environ.get("POSTGRES_DSN", "").strip()
    vault_key = os.environ.get("VAULT_KEY", "").strip()
    if not dsn or not vault_key:
        print("SKIP live Phase F hierarchy + pgvector test (env not set)")
        return
    try:
        from agent.config import load_settings
        from agent.graph import GraphDeps, build_company_graph, open_postgres_checkpointer
        from agent.hub import ToolHub
        from agent.llm import LLM
        from agent.memory import MemoryInjector
        from agent.store import PostgresStore
    except ImportError as exc:
        print(f"SKIP live Phase F test ({exc})")
        return

    settings = load_settings()
    tmp_ws = Path(tempfile.mkdtemp()).resolve()
    settings.workspaces_root = tmp_ws
    settings.max_graph_steps = 25

    store = PostgresStore(dsn, vault_key)
    await store.start()
    uid = f"__pf_{uuid.uuid4().hex[:6]}"
    sid = f"sess_{uuid.uuid4().hex[:10]}"
    tid = None
    cp_pool = None
    llm = None
    try:
        # 1. Test pgvector cosine + FTS hybrid search directly with deterministic 384-dim vectors.
        v_calc = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
        v_db = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)
        await store.upsert_memory(
            user_id=uid, project_key="calc-app", kind="pa_note",
            title="Boss UI style", content="Prefers dark mode rounded buttons", embedding=v_calc,
        )
        await store.upsert_memory(
            user_id=uid, project_key="db-app", kind="report",
            title="DB Tuning", content="Increased pool size", embedding=v_db,
        )
        import agent.store as store_mod
        orig_embed = store_mod.embed_text_async
        async def _fake_embed(_t):
            return v_calc
        store_mod.embed_text_async = _fake_embed
        try:
            hits = await store.hybrid_search_memories(uid, "dark theme calculator", limit=2)
            ok("hybrid pgvector search finds PA note first", bool(hits) and hits[0]["title"] == "Boss UI style", str(hits))
        finally:
            store_mod.embed_text_async = orig_embed

        # 2. Test full Boss -> CEO -> Manager -> Architect -> Coder -> DevOps -> QA -> CEO hierarchy.
        await store.save_session(uid, sid, store.empty_state())
        tid = await store.create_task(
            user_id=uid, title="Build calculator app", description="Host on free port",
            session_id=sid, owner_role="ceo", stage="intake", callback_on_complete=False,
        )

        seq = {"mgr": 0, "ceo": 0}
        async def handler(req, body, idx):
            sys_txt = body["messages"][0]["content"]
            if "CEO of an autonomous AI software company" in sys_txt:
                seq["ceo"] += 1
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps({
                    "repo_slug": "calc-demo",
                    "project_title": "Calculator Demo",
                    "manager_brief": "Build static HTML calculator inside workspaces/calc-demo.",
                    "acceptance_criteria": ["index.html works", "QA passes"],
                    "needs_preview": False,
                    "use_github_pr": False,
                })}}]})
            if "CEO reviewing completed work" in sys_txt:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps({
                    "decision": "approve",
                    "boss_summary": "Boss, the calculator app is verified and ready.",
                    "reason": "QA_PASS confirmed.",
                })}}]})
            if "Engineering Manager of an autonomous AI software company" in sys_txt:
                seq["mgr"] += 1
                nxt = {1: "architect", 2: "coder", 3: "ceo"}.get(seq["mgr"], "ceo")
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps({
                    "next": nxt, "brief": f"Brief for {nxt}", "reason": f"advance to {nxt}", "callback_urgency": "none",
                })}}]})
            if "Principal Architect" in sys_txt:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Spec complete: single-page calculator."}}]})
            if "Senior Software Engineer" in sys_txt:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Built index.html and committed."}}]})
            if "DevOps & Preview Engineer" in sys_txt:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Static preview healthy."}}]})
            if "QA & Code Reviewer" in sys_txt:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "QA_PASS: all criteria verified."}}]})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        async def _transport(r):
            return await handler(r, json.loads(r.content), 0)

        llm = LLM("http://mock/v1", "k", "auto:smart", retries_per_tier=0, backoff_base_sec=0.01)
        llm._http = httpx.AsyncClient(base_url="http://mock/v1/", transport=httpx.MockTransport(_transport))
        hub = ToolHub({})
        mem = MemoryInjector(settings)
        cp_pool, ck = await open_postgres_checkpointer(dsn)
        graph = build_company_graph(GraphDeps(settings, store, hub, llm, mem, None), checkpointer=ck)

        out = await graph.ainvoke(
            {
                "session_id": sid, "user_id": uid, "project_key": "calc-demo",
                "channel": "task_queue", "active_role": "ceo", "next_role": "ceo", "stage": "intake",
                "messages": [{"role": "user", "content": "Build calculator app"}],
                "active_task_id": tid, "task_goal": "Build calculator app",
                "callback_on_complete": False, "is_ai_repo": True,
                "qa_bounces": 0, "ceo_bounces": 0, "escalation_rounds": 0,
                "step_count": 0, "llm_call_count": 0, "approved_call_ids": [], "events": [],
            },
            config={"configurable": {"thread_id": sid}},
        )
        ok("hierarchy completed with CEO sign-off", out.get("stage") == "done" and out.get("next_role") == "done", str(out.get("stage")))
        t_full = await store.get_task(uid, tid)
        ok("child DAG created (3 specialists)", len(t_full["children"]) == 3, str([c["owner_role"] for c in t_full["children"]]))
        ok("work_reports saved in Postgres", len(t_full["reports"]) >= 4, str(len(t_full["reports"])))
        rep_files = list((tmp_ws / "_reports").rglob("*.md"))
        ok("work reports mirrored as markdown on disk", len(rep_files) >= 4, str(len(rep_files)))

        # Test escalation ticket CRUD
        eid = await store.create_escalation(
            user_id=uid, task_id=tid, from_role="coder", to_role="pm_supervisor",
            kind="approval", question="Can I serve static HTML instead of Flask?",
        )
        await store.resolve_escalation(eid, decision="approved", resolution="Yes, static is preferred.", user_id=uid)
        escs = await store.list_escalations(uid, task_id=tid)
        ok("escalation ticket persisted & resolved", len(escs) == 1 and escs[0]["decision"] == "approved", str(escs))

        # Test dedupe guard, update_task_details in-place, and resume clearing blocker_reason
        dup_tid = await store.create_task(
            user_id=uid, title="Create single HTML calculator file", repo_path="html-calc",
            owner_role="ceo", stage="intake",
        )
        await store.update_task_status(dup_tid, "blocked", blocker_reason="old error")
        sim = await store.find_recent_similar_task(uid, "html-calc", "Build HTML calculator file")
        ok("find_recent_similar_task detects duplicate by slug", sim is not None and sim["id"] == dup_tid, str(sim))
        sim_title = await store.find_recent_similar_task(uid, "other-slug", "Single HTML calculator file")
        ok("find_recent_similar_task detects duplicate by title overlap", sim_title is not None and sim_title["id"] == dup_tid, str(sim_title))
        upd = await store.update_task_details(
            uid, dup_tid, title="Single HTML Indian calendar", repo_path="indian-cal",
            instructions="Keep it simple in one file", status="queued", reset_to_intake=True,
        )
        ok("update_task_details modifies in place and clears blocker", upd is not None and upd["title"] == "Single HTML Indian calendar" and not upd["blocker_reason"] and (upd["meta_json"] or {}).get("boss_instructions") == "Keep it simple in one file", str(upd))
        await store.update_task_status(dup_tid, "blocked", blocker_reason="hit cap")
        await store.update_task_status(dup_tid, "queued", user_id=uid)
        resumed = await store.get_task(uid, dup_tid)
        ok("update_task_status(queued) clears stale blocker_reason", not resumed["blocker_reason"], str(resumed["blocker_reason"]))

        # Test ROLE_MAX_TOOL_CALLS cap forces architect handoff & blocked emits callback
        from agent.graph.workers import ROLE_MAX_TOOL_CALLS, make_worker_node
        ok("architect tool cap <= 3", ROLE_MAX_TOOL_CALLS["architect"] <= 3)

        class _FakeRedis:
            def __init__(self):
                self.callbacks = []
            async def set(self, *a, **kw):
                return True
        class _FakeHot:
            def __init__(self):
                self.client = _FakeRedis()
                self.enqueued = []
            async def enqueue_callback(self, payload):
                self.enqueued.append(payload)
        fhot = _FakeHot()
        wnode = make_worker_node(GraphDeps(settings, store, hub, llm, mem, fhot), "architect")
        blk = await wnode({"session_id": sid, "user_id": uid, "active_task_id": dup_tid, "step_count": 99, "max_steps": 10})
        ok("max_steps emits Boss blocker callback", blk["next_role"] == "blocked" and len(fhot.enqueued) == 1 and fhot.enqueued[0]["reason"] == "blocker", str(fhot.enqueued))
    finally:
        if cp_pool is not None:
            await cp_pool.close()
        if llm is not None:
            await llm.close()
        async with store._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM escalation_tickets WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM work_reports WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM shared_memories WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM tasks WHERE parent_task_id = %s", (tid,))
                await cur.execute("DELETE FROM tasks WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM sessions WHERE user_id = %s", (uid,))
        await store.close()


def test_xml_tool_leak_strip() -> None:
    try:
        from agent.voice.worker import _strip_xml_tool_leak
    except ImportError as exc:
        print(f"SKIP xml leak strip test ({exc})")
        return
    raw = "Okay Boss. <toolcall> <function=gettaskstatus> <parameter=taskid> t123 </parameter> </function> </toolcall>"
    cleaned = _strip_xml_tool_leak(raw)
    ok("xml toolcall stripped cleanly", cleaned == "Okay Boss.", repr(cleaned))
    ok("normal text untouched", _strip_xml_tool_leak("ETA is about 3 minutes.") == "ETA is about 3 minutes.")


def test_outbound_greeting_and_entry_router() -> None:
    from agent.callbacks.dispatcher import _build_greeting, _short_summary

    long_msg = "Task t_ca371a63a9f8e3d2 blocked because " + ("the build step failed repeatedly " * 10)
    short = _short_summary(long_msg, 160)
    ok("short summary capped cleanly", len(short) <= 163 and short.endswith("..."), repr(short))
    g = _build_greeting("blocker", long_msg)
    ok("blocker greeting concise and states reason", g.startswith("Boss, a task is blocked.") and len(g) <= 200, repr(g))

    try:
        from agent.graph.builder import _entry_router
        from agent.graph.pipeline import extract_file_bundle, validate_html
    except ImportError as exc:
        print(f"SKIP builder/pipeline direct import tests ({exc})")
        return

    b_files, b_sum = extract_file_bundle('```json\n{"files":[{"path":"workspaces/demo/index.html","content":"<!DOCTYPE html><html><head><style>body{}</style></head><body><h1>Hi</h1></body></html>"}],"summary":"ok"}\n```', "demo")
    ok("pipeline extracts and strips workspaces prefix", len(b_files) == 1 and b_files[0]["path"] == "index.html" and b_sum == "ok", str(b_files))
    b_bad, _ = extract_file_bundle('{"files":[{"path":"../.env","content":"SECRET=1"}]}', "demo")
    ok("pipeline rejects traversal and .env files", len(b_bad) == 0, str(b_bad))
    ok_h, _ = validate_html("<!DOCTYPE html><html><head><title>X</title><style>body{color:#fff}</style></head><body><h1>Hello World 3D</h1></body></html>")
    ok("validate_html accepts complete HTML", ok_h)
    bad_h, bad_iss = validate_html("<!DOCTYPE html><html><head><style>body{color:#fff")
    ok("validate_html rejects truncated HTML", not bad_h and len(bad_iss) >= 1, str(bad_iss))
    ok("entry router sends voice to concierge", _entry_router({"channel": "voice", "active_role": "coder"}) == "voice_concierge")
    ok("entry router resumes coder directly", _entry_router({"channel": "task_queue", "active_role": "coder"}) == "coder")
    ok("entry router resumes ceo directly", _entry_router({"channel": "task_queue", "active_role": "ceo"}) == "ceo")
    ok("entry router defaults unknown role to pm_supervisor", _entry_router({"channel": "task_queue", "active_role": "invalid"}) == "pm_supervisor")


async def test_ceo_review_empty_evidence_guard() -> None:
    try:
        from agent.graph.ceo import make_ceo_node
    except ImportError as exc:
        print(f"SKIP ceo_review guard test ({exc})")
        return

    class _NoopSettings:
        workspaces_root = Path(tempfile.mkdtemp()).resolve()

    class _NoopStore:
        pass

    class _FailLLM:
        async def chat_routed(self, *a, **kw):
            raise AssertionError("LLM must not be called when ceo_review has no evidence")

    class _Deps:
        settings = _NoopSettings()
        store = _NoopStore()
        llm = _FailLLM()

    ceo_node = make_ceo_node(_Deps())
    out = await ceo_node({
        "user_id": "me",
        "session_id": "sess_guard",
        "stage": "ceo_review",
        "evidence": {},
        "step_count": 1,
    })
    ok("ceo_review bounces empty evidence to coder", out.get("next_role") == "coder" and out.get("stage") == "coding", str(out))


async def main() -> None:
    await test_detached_span_generator_exit()
    test_embeddings_helpers_and_rrf()
    test_report_markdown_jail()
    test_zip_exclusions()
    test_ceo_json_parser()
    test_mcp_git_and_preview_helpers()
    test_xml_tool_leak_strip()
    test_outbound_greeting_and_entry_router()
    await test_ceo_review_empty_evidence_guard()
    await test_live_hierarchy_and_pgvector()
    print("\nAll Phase F tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
