"""Phase B verification tests: redaction, async store, migration helper, OTel sink, Redis Lua, Postgres.

Local mode runs offline unit checks (no Redis/Postgres needed).
When REDIS_URL and POSTGRES_DSN are set in environment (e.g. on the VM), live integration
checks run too.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.observability import (  # noqa: E402
    REDACTED,
    PostgresSpanExporter,
    redact_dict,
    redact_value,
)
from agent.store import SqliteStore, message_dedupe_key  # noqa: E402


def ok(label: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    print(f"PASS {label}")


def test_redaction() -> None:
    sample = {
        "Authorization": "Bearer super-secret-jwt-value",
        "nested": {
            "password": "my-real-password",
            "api_key": "sk-1234567890abcdefghijklmnop",
            "note": "called with freellm_abcdefghijklmnop and postgresql://user:pass@127.0.0.1:5432/db",
            "safe": "hello world",
        },
        "cookie": "sid=abc",
        "github": "ghp_1234567890abcdef123456",
        "agent_key": "ah-1234567890abcdef123456",
    }
    cleaned = redact_dict(sample)
    serialized = json.dumps(cleaned)
    for secret in (
        "super-secret-jwt-value",
        "my-real-password",
        "sk-1234567890abcdefghijklmnop",
        "freellm_abcdefghijklmnop",
        "user:pass@",
        "sid=abc",
        "ghp_1234567890abcdef123456",
        "ah-1234567890abcdef123456",
    ):
        ok(f"redacts {secret[:12]}", secret not in serialized, serialized)
    ok("preserves safe field", cleaned["nested"]["safe"] == "hello world", cleaned)
    ok("masks key-based secret", cleaned["Authorization"] == REDACTED, cleaned)
    ok("redacts bytes safely", redact_value(b"abc") == "<bytes:3>")

    tok_cleaned = redact_dict({"memory.used_tokens": 120, "llm.total_tokens": 42, "api_key": "x", "access_token": "y"})
    ok("preserves memory.used_tokens", tok_cleaned["memory.used_tokens"] == 120, tok_cleaned)
    ok("preserves llm.total_tokens", tok_cleaned["llm.total_tokens"] == 42, tok_cleaned)
    ok("still masks api_key and access_token", tok_cleaned["api_key"] == REDACTED and tok_cleaned["access_token"] == REDACTED, tok_cleaned)


async def test_sqlite_store() -> None:
    tmp = Path(tempfile.mkdtemp())
    db = tmp / "agent.db"
    key = Fernet.generate_key().decode()
    store = SqliteStore(db, key)
    await store.start()
    try:
        await store.set_credentials("alice", "demo", {"password": "top-secret-value"})
        ok("sqlite encrypts credentials at rest", b"top-secret-value" not in db.read_bytes())
        ok("sqlite decrypts credentials", (await store.get_credentials("alice", "demo")) == {"password": "top-secret-value"})
        ok("sqlite isolates users", (await store.get_credentials("bob", "demo")) is None)

        wrong_store = SqliteStore(db, Fernet.generate_key().decode())
        ok("sqlite returns None on wrong VAULT_KEY", (await wrong_store.get_credentials("alice", "demo")) is None)
        await wrong_store.close()

        sid = store.new_session_id()
        await store.save_session("alice", sid, {"messages": [{"role": "user", "content": "hi"}], "loaded_apps": [], "pending": None, "approved": []})
        ok("sqlite loads own session", (await store.load_session("alice", sid)) is not None)
        ok("sqlite blocks cross-user session read", (await store.load_session("bob", sid)) is None)

        await store.log_tool_call(
            user_id="alice",
            session_id=sid,
            app="git_github",
            tool="push",
            arguments={"branch": "main", "token": "ghp_1234567890abcdef123456"},
            ok=True,
            duration_ms=42,
            trace_id="0" * 32,
        )
        raw_log = store._db.execute("SELECT args_redacted FROM tool_audit_logs").fetchone()[0]
        ok("sqlite tool_audit_logs redacted", "ghp_" not in raw_log and "main" in raw_log, raw_log)
    finally:
        await store.close()


def test_migration_dry_run_and_dedupe() -> None:
    tmp = Path(tempfile.mkdtemp())
    db = tmp / "agent.db"
    vault_key = Fernet.generate_key().decode()
    fernet = Fernet(vault_key.encode())
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE credentials (user_id TEXT, app TEXT, secret BLOB, PRIMARY KEY (user_id, app));
        CREATE TABLE sessions (id TEXT PRIMARY KEY, user_id TEXT, state TEXT, updated REAL);
        """
    )
    con.execute("INSERT INTO credentials VALUES (?,?,?)", ("alice", "demo", fernet.encrypt(b'{"k":"v"}')))
    con.execute(
        "INSERT INTO sessions VALUES (?,?,?,?)",
        ("s1", "alice", json.dumps({"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]}), 1700000000.0),
    )
    con.commit()
    con.close()

    env = {**os.environ, "VAULT_KEY": vault_key}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "migrate_sqlite_to_pg.py"), "--sqlite-path", str(db), "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    ok("migration dry-run succeeds", proc.returncode == 0, proc.stderr + proc.stdout)
    ok("migration reports decrypt_ok=1", "decrypt_ok=1" in proc.stdout, proc.stdout)
    ok("migration reports backfill_messages=2", "backfill_messages=2" in proc.stdout, proc.stdout)
    ok("dedupe key is deterministic", message_dedupe_key("s1", 0, "user", "hello") == message_dedupe_key("s1", 0, "user", "hello"))
    ok("dedupe key varies by index", message_dedupe_key("s1", 0, "user", "hello") != message_dedupe_key("s1", 1, "user", "hello"))


def test_exporter_backpressure() -> None:
    exp = PostgresSpanExporter(dsn="postgresql://invalid:invalid@127.0.0.1:1/none", service_name="test", max_queue_size=3)
    for i in range(6):
        exp._enqueue((f"t{i}", f"s{i}", None, "op", "test", "OK", 0, 1.0, "{}"))
    ok("exporter drops oldest on overflow", exp.dropped_count == 3, str(exp.dropped_count))
    exp._drain_to_db()
    ok("exporter swallows unreachable DB without raising", True)
    exp.shutdown()


async def test_live_redis() -> None:
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if not redis_url:
        print("SKIP live Redis tests (REDIS_URL not set)")
        return
    from agent.hot_state import HotState

    hs = HotState(redis_url)
    await hs.start()
    call_id = f"test_{uuid.uuid4().hex}"
    lock_name = f"lock_{uuid.uuid4().hex}"
    try:
        epochs = await asyncio.gather(*(hs.bump_epoch_and_mark_barge_in(call_id, f"u_{i}") for i in range(50)))
        ok("redis 50 concurrent barge-in bumps produce 1..50", sorted(epochs) == list(range(1, 51)), str(sorted(epochs)))

        state = await hs.get_call_state(call_id)
        ok("redis call state tracks latest epoch", int(state["turn_epoch"]) == 50, str(state))

        await hs.append_turn(call_id, {"role": "user", "text": "stop"})
        turns = await hs.get_turns(call_id)
        ok("redis rolling turn buffer round-trips", len(turns) == 1 and turns[0]["text"] == "stop", str(turns))

        owner = await hs.acquire_lock(lock_name, ttl_ms=5000)
        ok("redis lock acquired", owner is not None)
        ok("redis second acquire blocked", (await hs.acquire_lock(lock_name, ttl_ms=5000)) is None)
        ok("redis non-owner release refused", (await hs.release_lock(lock_name, "wrong-owner")) is False)
        ok("redis owner release succeeds", (await hs.release_lock(lock_name, owner)) is True)

        await hs.set_mobile_presence("test_user", "foreground", ttl=15)
        ok("redis mobile presence stored", (await hs.get_mobile_presence("test_user")) == "foreground")

        entry_id = await hs.enqueue_callback({"call_id": call_id, "reason": "test_probe"})
        ok("redis callback stream enqueue ok", bool(entry_id))
        await hs.client.xdel("callbacks:outbound", entry_id)
        await hs.client.delete(f"call:state:{call_id}", f"call:epoch:{call_id}", f"call:turns:{call_id}", "presence:mobile:test_user")
    finally:
        await hs.close()


async def test_live_postgres() -> None:
    dsn = os.environ.get("POSTGRES_DSN", "").strip()
    vault_key = os.environ.get("VAULT_KEY", "").strip()
    if not dsn or not vault_key:
        print("SKIP live Postgres tests (POSTGRES_DSN/VAULT_KEY not set)")
        return
    from agent.store import PostgresStore

    store = PostgresStore(dsn, vault_key)
    await store.start()
    probe_user = f"__test_{uuid.uuid4().hex[:8]}"
    try:
        await store.set_credentials(probe_user, "probe_app", {"secret_field": "roundtrip-check"})
        got = await store.get_credentials(probe_user, "probe_app")
        ok("postgres BYTEA Fernet round-trip", got == {"secret_field": "roundtrip-check"}, str(got))
        await store.delete_credentials(probe_user, "probe_app")

        sid = store.new_session_id()
        await store.save_session(probe_user, sid, store.empty_state())
        await store.append_message(session_id=sid, user_id=probe_user, role="user", speaker="mobile_owner", content="hello phase b")
        mem_id = await store.upsert_memory(
            user_id=probe_user, project_key="testproj", kind="decision",
            title="Use Piper TTS", content="Lightweight ARM64 English TTS pinned to 1 thread", pinned=False,
        )
        hits = await store.search_memories(probe_user, "Piper ARM64", project_key="testproj")
        ok("postgres shared_memories FTS search", any(h["id"] == mem_id for h in hits), str(hits))

        await store.log_tool_call(
            user_id=probe_user, session_id=sid, app="git_github", tool="push",
            arguments={"branch": "main", "token": "ghp_1234567890abcdef123456"},
            ok=True, duration_ms=15, trace_id="1" * 32,
        )
        async with store._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT args_redacted::text FROM tool_audit_logs WHERE user_id = %s", (probe_user,))
                args_txt = (await cur.fetchone())[0]
                ok("postgres tool_audit_logs redacts secrets", "ghp_" not in args_txt, args_txt)
                # Clean up synthetic rows
                await cur.execute("DELETE FROM tool_audit_logs WHERE user_id = %s", (probe_user,))
                await cur.execute("DELETE FROM shared_memories WHERE user_id = %s", (probe_user,))
                await cur.execute("DELETE FROM sessions WHERE user_id = %s", (probe_user,))
    finally:
        await store.close()


async def main() -> None:
    test_redaction()
    await test_sqlite_store()
    test_migration_dry_run_and_dedupe()
    test_exporter_backpressure()
    await test_live_redis()
    await test_live_postgres()
    print("\nAll Phase B tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
