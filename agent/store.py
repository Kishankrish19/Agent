"""Dual-backend storage: PostgreSQL 16 (production) and SQLite (tests / rollback).

Both backends keep the exact same Fernet VAULT_KEY ciphertext format for credentials.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from .observability import redact_dict

log = logging.getLogger("agent.store")


def message_dedupe_key(session_id: str, index: int, role: str, content: str) -> str:
    payload = f"{session_id}|{index}|{role}|{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class BaseStore:
    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def empty_state() -> dict:
        return {"messages": [], "loaded_apps": [], "pending": None, "approved": []}

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def ping(self) -> bool:
        return True


class SqliteStore(BaseStore):
    """Lightweight SQLite backend retained for local E2E tests and Phase B rollback."""

    def __init__(self, db_path: Path, vault_key: str):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fernet = Fernet(vault_key.encode())
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS credentials (
                user_id TEXT, app TEXT, secret BLOB, PRIMARY KEY (user_id, app));
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, user_id TEXT, state TEXT, updated REAL);
            CREATE TABLE IF NOT EXISTS tool_audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT, session_id TEXT, task_id TEXT, user_id TEXT,
                agent_role TEXT, app TEXT, tool TEXT, args_redacted TEXT,
                ok INTEGER, duration_ms INTEGER, error_excerpt TEXT, created REAL);
            """
        )

    async def close(self) -> None:
        self._db.close()

    async def ping(self) -> bool:
        try:
            self._db.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    # --- credentials ---------------------------------------------------------
    async def set_credentials(self, user: str, app: str, values: dict) -> None:
        secret = self._fernet.encrypt(json.dumps(values).encode())
        with self._db:
            self._db.execute("REPLACE INTO credentials VALUES (?,?,?)", (user, app, secret))

    async def get_credentials(self, user: str, app: str) -> dict | None:
        row = self._db.execute(
            "SELECT secret FROM credentials WHERE user_id=? AND app=?", (user, app)
        ).fetchone()
        if not row:
            return None
        try:
            return json.loads(self._fernet.decrypt(bytes(row[0])))
        except InvalidToken:  # VAULT_KEY changed
            return None

    async def delete_credentials(self, user: str, app: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM credentials WHERE user_id=? AND app=?", (user, app))

    # --- sessions ------------------------------------------------------------
    async def load_session(self, user: str, session_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT state FROM sessions WHERE id=? AND user_id=?", (session_id, user)
        ).fetchone()
        return json.loads(row[0]) if row else None

    async def save_session(self, user: str, session_id: str, state: dict) -> None:
        with self._db:
            self._db.execute(
                "REPLACE INTO sessions VALUES (?,?,?,?)",
                (session_id, user, json.dumps(state), time.time()),
            )

    async def delete_session(self, user: str, session_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM sessions WHERE id=? AND user_id=?", (session_id, user))

    # --- audit & transcript hooks --------------------------------------------
    async def append_message(self, **kwargs) -> None:
        pass

    async def log_tool_call(
        self,
        *,
        user_id: str,
        app: str,
        tool: str,
        arguments: dict[str, Any] | None,
        ok: bool,
        duration_ms: int | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        agent_role: str = "agent",
        trace_id: str | None = None,
        approval_id: str | None = None,
        error_excerpt: str | None = None,
    ) -> None:
        with self._db:
            self._db.execute(
                """
                INSERT INTO tool_audit_logs (
                    trace_id, session_id, task_id, user_id, agent_role,
                    app, tool, args_redacted, ok, duration_ms, error_excerpt, created
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    trace_id,
                    session_id,
                    task_id,
                    user_id,
                    agent_role,
                    app,
                    tool,
                    json.dumps(redact_dict(arguments)),
                    1 if ok else 0,
                    duration_ms,
                    (error_excerpt or "")[:400] or None,
                    time.time(),
                ),
            )


class PostgresStore(BaseStore):
    """Async PostgreSQL 16 repository powered by psycopg v3 pool."""

    def __init__(self, dsn: str, vault_key: str, min_size: int = 1, max_size: int = 8):
        self._dsn = dsn
        self._fernet = Fernet(vault_key.encode())
        self._min_size = min_size
        self._max_size = max_size
        self._pool = None

    async def start(self) -> None:
        from psycopg_pool import AsyncConnectionPool

        self._pool = AsyncConnectionPool(
            conninfo=self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            open=False,
        )
        await self._pool.open(wait=True, timeout=15)
        log.info("PostgreSQL pool opened (min=%d, max=%d)", self._min_size, self._max_size)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ping(self) -> bool:
        if self._pool is None:
            return False
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
                    await cur.fetchone()
            return True
        except Exception:
            return False

    # --- credentials ---------------------------------------------------------
    async def set_credentials(self, user: str, app: str, values: dict) -> None:
        secret = self._fernet.encrypt(json.dumps(values).encode())
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO credentials (user_id, app, secret, updated_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (user_id, app)
                    DO UPDATE SET secret = EXCLUDED.secret, updated_at = NOW()
                    """,
                    (user, app, bytes(secret)),
                )

    async def get_credentials(self, user: str, app: str) -> dict | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT secret FROM credentials WHERE user_id = %s AND app = %s",
                    (user, app),
                )
                row = await cur.fetchone()
        if not row:
            return None
        try:
            return json.loads(self._fernet.decrypt(bytes(row[0])))
        except InvalidToken:  # VAULT_KEY changed
            return None

    async def delete_credentials(self, user: str, app: str) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM credentials WHERE user_id = %s AND app = %s",
                    (user, app),
                )

    # --- sessions ------------------------------------------------------------
    async def load_session(self, user: str, session_id: str) -> dict | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT state FROM sessions WHERE id = %s AND user_id = %s",
                    (session_id, user),
                )
                row = await cur.fetchone()
        if not row:
            return None
        return row[0] if isinstance(row[0], dict) else json.loads(row[0])

    async def save_session(self, user: str, session_id: str, state: dict) -> None:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO sessions (id, user_id, state, created_at, updated_at)
                    VALUES (%s, %s, %s, NOW(), NOW())
                    ON CONFLICT (id)
                    DO UPDATE SET state = EXCLUDED.state, updated_at = NOW()
                    WHERE sessions.user_id = EXCLUDED.user_id
                    """,
                    (session_id, user, Jsonb(state)),
                )

    async def delete_session(self, user: str, session_id: str) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = %s AND user_id = %s",
                    (session_id, user),
                )

    # --- durable transcripts -------------------------------------------------
    async def append_message(
        self,
        *,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        speaker: str | None = None,
        call_id: str | None = None,
        turn_epoch: int | None = None,
        intended_text: str | None = None,
        barge_in_truncated: bool = False,
        stt_confidence: float | None = None,
        model_used: str | None = None,
        latency_ms: int | None = None,
        trace_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO session_messages (
                        session_id, user_id, dedupe_key, call_id, turn_epoch,
                        role, speaker, content, intended_text, barge_in_truncated,
                        stt_confidence, model_used, latency_ms, trace_id
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (dedupe_key) DO NOTHING
                    """,
                    (
                        session_id,
                        user_id,
                        dedupe_key,
                        call_id,
                        turn_epoch,
                        role,
                        speaker,
                        content,
                        intended_text,
                        barge_in_truncated,
                        stt_confidence,
                        model_used,
                        latency_ms,
                        trace_id,
                    ),
                )

    # --- audit logs ----------------------------------------------------------
    async def log_tool_call(
        self,
        *,
        user_id: str,
        app: str,
        tool: str,
        arguments: dict[str, Any] | None,
        ok: bool,
        duration_ms: int | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        agent_role: str = "agent",
        trace_id: str | None = None,
        approval_id: str | None = None,
        error_excerpt: str | None = None,
    ) -> None:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO tool_audit_logs (
                        trace_id, session_id, task_id, user_id, agent_role,
                        app, tool, args_redacted, ok, duration_ms, approval_id, error_excerpt
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        trace_id,
                        session_id,
                        task_id,
                        user_id,
                        agent_role,
                        app,
                        tool,
                        Jsonb(redact_dict(arguments)),
                        ok,
                        duration_ms,
                        approval_id,
                        (error_excerpt or "")[:400] or None,
                    ),
                )

    async def log_callback(
        self,
        *,
        call_id: str,
        user_id: str,
        direction: str,
        reason: str,
        room_name: str,
        urgency: str = "normal",
        task_id: str | None = None,
        push_channel: str | None = None,
        summary_preview: str | None = None,
    ) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO callback_audit_logs (
                        call_id, user_id, task_id, direction, reason, urgency,
                        room_name, push_channel, summary_preview
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (call_id) DO NOTHING
                    """,
                    (
                        call_id,
                        user_id,
                        task_id,
                        direction,
                        reason,
                        urgency,
                        room_name,
                        push_channel,
                        summary_preview,
                    ),
                )

    # --- tasks & shared memory (ready for Phase C) ---------------------------
    async def create_task(
        self,
        *,
        user_id: str,
        title: str,
        description: str = "",
        session_id: str | None = None,
        parent_task_id: str | None = None,
        depends_on: list[str] | None = None,
        owner_role: str = "supervisor",
        priority: int = 5,
        repo_path: str | None = None,
        branch: str | None = None,
    ) -> str:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO tasks (
                        user_id, session_id, parent_task_id, depends_on, title,
                        description, owner_role, priority, repo_path, branch
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    RETURNING id
                    """,
                    (
                        user_id,
                        session_id,
                        parent_task_id,
                        Jsonb(depends_on or []),
                        title,
                        description,
                        owner_role,
                        priority,
                        repo_path,
                        branch,
                    ),
                )
                return (await cur.fetchone())[0]

    async def upsert_memory(
        self,
        *,
        user_id: str,
        project_key: str,
        kind: str,
        title: str,
        content: str,
        pinned: bool = False,
        source_task_id: str | None = None,
    ) -> str:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO shared_memories (
                        user_id, project_key, kind, title, content, pinned, source_task_id
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s)
                    RETURNING id
                    """,
                    (user_id, project_key, kind, title, content, pinned, source_task_id),
                )
                return (await cur.fetchone())[0]

    async def search_memories(self, user_id: str, query: str, project_key: str | None = None, limit: int = 8) -> list[dict]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if project_key:
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned
                        FROM shared_memories
                        WHERE user_id = %s AND project_key IN (%s, 'global')
                          AND (pinned OR tsv @@ plainto_tsquery('english', %s))
                        ORDER BY pinned DESC, ts_rank(tsv, plainto_tsquery('english', %s)) DESC, updated_at DESC
                        LIMIT %s
                        """,
                        (user_id, project_key, query, query, limit),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned
                        FROM shared_memories
                        WHERE user_id = %s
                          AND (pinned OR tsv @@ plainto_tsquery('english', %s))
                        ORDER BY pinned DESC, ts_rank(tsv, plainto_tsquery('english', %s)) DESC, updated_at DESC
                        LIMIT %s
                        """,
                        (user_id, query, query, limit),
                    )
                rows = await cur.fetchall()
        return [
            {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
            for r in rows
        ]

    # --- encrypted device tokens (Android FCM in Phase E) --------------------
    async def register_device_token(
        self, *, user_id: str, platform: str, push_token: str, device_label: str = ""
    ) -> str:
        enc = self._fernet.encrypt(push_token.encode("utf-8"))
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO device_tokens (user_id, platform, push_token_enc, device_label)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (user_id, platform, bytes(enc), device_label),
                )
                return (await cur.fetchone())[0]

    # --- maintenance ---------------------------------------------------------
    async def prune_otel_spans(self, retention_days: int = 14) -> int:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM otel_spans WHERE created_at < NOW() - make_interval(days => %s)",
                    (int(retention_days),),
                )
                return cur.rowcount or 0


def build_store(settings) -> BaseStore:
    if settings.storage_backend == "postgres":
        return PostgresStore(settings.postgres_dsn, settings.vault_key)
    return SqliteStore(settings.db_path, settings.vault_key)


Store = SqliteStore
