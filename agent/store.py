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

from .embeddings import embed_text_async, rrf_fuse, vector_literal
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

    # --- tasks & shared memory (Phase C + Phase F) ---------------------------
    async def create_task(
        self,
        *,
        user_id: str,
        title: str,
        description: str = "",
        session_id: str | None = None,
        parent_task_id: str | None = None,
        depends_on: list[str] | None = None,
        owner_role: str = "ceo",
        priority: int = 5,
        repo_path: str | None = None,
        branch: str | None = None,
        stage: str = "intake",
        callback_on_complete: bool = True,
        evidence_json: dict[str, Any] | None = None,
        meta_json: dict[str, Any] | None = None,
    ) -> str:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO tasks (
                        user_id, session_id, parent_task_id, depends_on, title,
                        description, owner_role, priority, repo_path, branch,
                        stage, callback_on_complete, evidence_json, meta_json
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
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
                        stage,
                        bool(callback_on_complete),
                        Jsonb(evidence_json or {}),
                        Jsonb(meta_json or {}),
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
        embedding: list[float] | None = None,
    ) -> str:
        vec = embedding if embedding is not None else await embed_text_async(f"{title}\n{content}")
        vec_lit = vector_literal(vec)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO shared_memories (
                        user_id, project_key, kind, title, content, pinned, source_task_id, embedding
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)
                    RETURNING id
                    """,
                    (user_id, project_key, kind, title, content, pinned, source_task_id, vec_lit),
                )
                return (await cur.fetchone())[0]

    async def hybrid_search_memories(
        self, user_id: str, query: str, project_key: str | None = None, limit: int = 8
    ) -> list[dict]:
        """Hybrid FTS + pgvector cosine search fused with Reciprocal Rank Fusion (RRF)."""
        q = (query or "").strip()
        if not q:
            return await self.list_memories(user_id, project_key=project_key, limit=limit)
        fts_rows = await self.search_memories(user_id, q, project_key=project_key, limit=max(limit, 8))
        vec = await embed_text_async(q)
        vec_lit = vector_literal(vec)
        if not vec_lit:
            return fts_rows[:limit]
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if project_key:
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned
                        FROM shared_memories
                        WHERE user_id = %s AND project_key IN (%s, 'global')
                          AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (user_id, project_key, vec_lit, max(limit, 8)),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned
                        FROM shared_memories
                        WHERE user_id = %s AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (user_id, vec_lit, max(limit, 8)),
                    )
                vec_rows = [
                    {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
                    for r in await cur.fetchall()
                ]
        return rrf_fuse(fts_rows, vec_rows, limit=limit)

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
        tok_hash = hashlib.sha256(push_token.encode("utf-8")).hexdigest()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO device_tokens (user_id, platform, push_token_enc, device_label, token_sha256)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (user_id, platform, bytes(enc), device_label, tok_hash),
                )
                return (await cur.fetchone())[0]

    async def upsert_device_token(
        self,
        *,
        user_id: str,
        device_id: str,
        platform: str,
        push_token: str,
        device_label: str = "",
    ) -> dict[str, Any]:
        """Encrypt and upsert an Android FCM token, detecting rotation cleanly."""
        enc = self._fernet.encrypt(push_token.encode("utf-8"))
        tok_hash = hashlib.sha256(push_token.encode("utf-8")).hexdigest()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT token_sha256, active FROM device_tokens WHERE user_id = %s AND device_id = %s",
                    (user_id, device_id),
                )
                prev = await cur.fetchone()
                rotated = bool(prev is not None and prev[0] and prev[0] != tok_hash)
                await cur.execute(
                    """
                    INSERT INTO device_tokens (
                        user_id, device_id, platform, push_token_enc, token_sha256,
                        device_label, active, last_seen_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, TRUE, NOW(), NOW())
                    ON CONFLICT (user_id, device_id) WHERE device_id IS NOT NULL
                    DO UPDATE SET
                        platform = EXCLUDED.platform,
                        push_token_enc = EXCLUDED.push_token_enc,
                        token_sha256 = EXCLUDED.token_sha256,
                        device_label = EXCLUDED.device_label,
                        active = TRUE,
                        last_seen_at = NOW(),
                        updated_at = NOW()
                    """,
                    (user_id, device_id, platform, bytes(enc), tok_hash, device_label),
                )
        return {"device_id": device_id, "platform": platform, "active": True, "rotated": rotated}

    async def list_devices(self, user_id: str) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, device_id, platform, device_label, active, last_seen_at, updated_at
                    FROM device_tokens WHERE user_id = %s
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                )
                rows = await cur.fetchall()
        return [
            {
                "id": r[0],
                "device_id": r[1],
                "platform": r[2],
                "device_label": r[3] or "",
                "active": bool(r[4]),
                "last_seen_at": r[5].isoformat() if r[5] else None,
                "updated_at": r[6].isoformat() if r[6] else None,
            }
            for r in rows
        ]

    async def revoke_device(self, user_id: str, device_id: str) -> bool:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE device_tokens
                    SET active = FALSE, push_token_enc = %s, token_sha256 = NULL, updated_at = NOW()
                    WHERE user_id = %s AND device_id = %s
                    """,
                    (b"", user_id, device_id),
                )
                return bool(cur.rowcount)

    async def get_active_fcm_tokens(self, user_id: str) -> list[dict[str, str]]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT device_id, push_token_enc, token_sha256
                    FROM device_tokens
                    WHERE user_id = %s AND platform = 'android' AND active = TRUE
                    """,
                    (user_id,),
                )
                rows = await cur.fetchall()
        out = []
        for device_id, enc, tok_hash in rows:
            if not enc:
                continue
            try:
                tok = self._fernet.decrypt(bytes(enc)).decode("utf-8")
            except InvalidToken:
                continue
            out.append({"device_id": device_id or "", "token": tok, "token_sha256": tok_hash or ""})
        return out

    async def deactivate_token_by_hash(self, token_sha256: str) -> int:
        if not token_sha256:
            return 0
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE device_tokens
                    SET active = FALSE, push_token_enc = %s, updated_at = NOW()
                    WHERE token_sha256 = %s AND active = TRUE
                    """,
                    (b"", token_sha256),
                )
                return cur.rowcount or 0

    # --- Phase E: race-safe callback audit lifecycle -------------------------
    async def log_callback_full(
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
        push_status: str | None = None,
        summary_preview: str | None = None,
        greeting_text: str | None = None,
        ring_started_at=None,
        expires_at=None,
        outcome: str = "initiated",
    ) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                valid_task_id = task_id
                if valid_task_id:
                    await cur.execute("SELECT 1 FROM tasks WHERE id = %s", (valid_task_id,))
                    if await cur.fetchone() is None:
                        valid_task_id = None
                await cur.execute(
                    """
                    INSERT INTO callback_audit_logs (
                        call_id, user_id, task_id, direction, reason, urgency,
                        room_name, push_channel, push_status, summary_preview,
                        greeting_text, ring_started_at, expires_at, outcome
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (call_id) DO NOTHING
                    """,
                    (
                        call_id, user_id, valid_task_id, direction, reason, urgency,
                        room_name, push_channel, push_status, summary_preview,
                        greeting_text, ring_started_at, expires_at, outcome,
                    ),
                )

    async def get_callback(self, user_id: str, call_id: str) -> dict[str, Any] | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT call_id, room_name, reason, urgency, summary_preview,
                           outcome, push_status, expires_at, task_id, greeting_text
                    FROM callback_audit_logs WHERE call_id = %s AND user_id = %s
                    """,
                    (call_id, user_id),
                )
                r = await cur.fetchone()
        if not r:
            return None
        return {
            "call_id": r[0], "room_name": r[1], "reason": r[2], "urgency": r[3],
            "summary_preview": r[4] or "", "outcome": r[5], "push_status": r[6],
            "expires_at": r[7], "task_id": r[8], "greeting_text": r[9] or "",
        }

    async def mark_callback_push(
        self, call_id: str, *, push_status: str, retry_count: int = 0, error_detail: str | None = None
    ) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE callback_audit_logs
                    SET push_status = %s, retry_count = %s, error_detail = %s
                    WHERE call_id = %s
                    """,
                    (push_status, int(retry_count), (error_detail or "")[:400] or None, call_id),
                )

    async def mark_callback_answered(self, user_id: str, call_id: str) -> bool:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE callback_audit_logs
                    SET answered_at = COALESCE(answered_at, NOW()), outcome = 'answered'
                    WHERE call_id = %s AND user_id = %s AND outcome = 'initiated'
                      AND (expires_at IS NULL OR expires_at > NOW())
                    """,
                    (call_id, user_id),
                )
                return bool(cur.rowcount)

    async def mark_callback_declined(self, user_id: str, call_id: str, reason: str = "") -> bool:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE callback_audit_logs
                    SET ended_at = NOW(), outcome = 'declined', decline_reason = %s
                    WHERE call_id = %s AND user_id = %s AND outcome = 'initiated'
                    """,
                    ((reason or "")[:120] or None, call_id, user_id),
                )
                return bool(cur.rowcount)

    async def mark_callback_timeout(self, call_id: str) -> bool:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE callback_audit_logs
                    SET ended_at = NOW(), outcome = 'timeout'
                    WHERE call_id = %s AND outcome = 'initiated'
                    """,
                    (call_id,),
                )
                return bool(cur.rowcount)

    # --- maintenance ---------------------------------------------------------
    async def prune_otel_spans(self, retention_days: int = 14) -> int:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM otel_spans WHERE created_at < NOW() - make_interval(days => %s)",
                    (int(retention_days),),
                )
                return cur.rowcount or 0

    # --- Phase C: memory snapshot, tasks, approvals, summaries ---------------
    async def set_session_summary(self, user_id: str, session_id: str, summary: str) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE sessions SET summary = %s, updated_at = NOW() WHERE id = %s AND user_id = %s",
                    (summary, session_id, user_id),
                )

    async def load_memory_snapshot(
        self, *, user_id: str, session_id: str, project_key: str, query: str
    ) -> dict[str, Any]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, project_key, kind, title, content, pinned
                    FROM shared_memories
                    WHERE user_id = %s AND project_key IN (%s, 'global') AND pinned = TRUE
                      AND kind IN ('preference', 'invariant', 'pa_note')
                    ORDER BY updated_at DESC LIMIT 12
                    """,
                    (user_id, project_key),
                )
                pinned = [
                    {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
                    for r in await cur.fetchall()
                ]
                await cur.execute(
                    """
                    SELECT id, project_key, kind, title, content, pinned
                    FROM shared_memories
                    WHERE user_id = %s AND project_key IN (%s, 'global') AND kind = 'brief'
                    ORDER BY (project_key = %s) DESC, updated_at DESC LIMIT 3
                    """,
                    (user_id, project_key, project_key),
                )
                briefs = [
                    {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
                    for r in await cur.fetchall()
                ]
                await cur.execute(
                    """
                    SELECT id, app, tool, status, task_id
                    FROM approvals
                    WHERE user_id = %s AND status = 'pending'
                    ORDER BY created_at DESC LIMIT 10
                    """,
                    (user_id,),
                )
                pending_approvals = [
                    {"id": r[0], "app": r[1], "tool": r[2], "status": r[3], "task_id": r[4]}
                    for r in await cur.fetchall()
                ]
                await cur.execute(
                    """
                    SELECT id, title, owner_role, status, depends_on, branch, blocker_reason
                    FROM tasks
                    WHERE user_id = %s AND status IN ('queued', 'running', 'blocked', 'waiting_approval')
                    ORDER BY priority ASC, created_at ASC LIMIT 20
                    """,
                    (user_id,),
                )
                tasks = [
                    {
                        "id": r[0], "title": r[1], "owner_role": r[2], "status": r[3],
                        "depends_on": r[4] or [], "branch": r[5], "blocker_reason": r[6],
                    }
                    for r in await cur.fetchall()
                ]
                await cur.execute(
                    "SELECT summary FROM sessions WHERE id = %s AND user_id = %s",
                    (session_id, user_id),
                )
                row = await cur.fetchone()
                summary = row[0] if row and row[0] else ""

                fts_hits: list[dict[str, Any]] = []
                if (query or "").strip():
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned
                        FROM shared_memories
                        WHERE user_id = %s AND project_key IN (%s, 'global')
                          AND tsv @@ plainto_tsquery('english', %s)
                        ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC, updated_at DESC
                        LIMIT 6
                        """,
                        (user_id, project_key, query, query),
                    )
                    fts_only = [
                        {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
                        for r in await cur.fetchall()
                    ]
                    vec = await embed_text_async(query)
                    vec_lit = vector_literal(vec)
                    if vec_lit:
                        await cur.execute(
                            """
                            SELECT id, project_key, kind, title, content, pinned
                            FROM shared_memories
                            WHERE user_id = %s AND project_key IN (%s, 'global')
                              AND embedding IS NOT NULL
                            ORDER BY embedding <=> %s::vector ASC
                            LIMIT 6
                            """,
                            (user_id, project_key, vec_lit),
                        )
                        vec_rows = [
                            {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
                            for r in await cur.fetchall()
                        ]
                        fts_hits = rrf_fuse(fts_only, vec_rows, limit=6)
                    else:
                        fts_hits = fts_only
        return {
            "pinned": pinned,
            "briefs": briefs,
            "pending_approvals": pending_approvals,
            "tasks": tasks,
            "summary": summary,
            "fts_hits": fts_hits,
        }

    async def list_memories(self, user_id: str, project_key: str | None = None, limit: int = 30) -> list[dict]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if project_key:
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned, updated_at
                        FROM shared_memories WHERE user_id = %s AND project_key = %s
                        ORDER BY pinned DESC, updated_at DESC LIMIT %s
                        """,
                        (user_id, project_key, limit),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT id, project_key, kind, title, content, pinned, updated_at
                        FROM shared_memories WHERE user_id = %s
                        ORDER BY pinned DESC, updated_at DESC LIMIT %s
                        """,
                        (user_id, limit),
                    )
                rows = await cur.fetchall()
        return [
            {
                "id": r[0], "project_key": r[1], "kind": r[2], "title": r[3],
                "content": r[4], "pinned": r[5], "updated_at": r[6].isoformat() if r[6] else None,
            }
            for r in rows
        ]

    async def list_tasks(
        self, user_id: str, status: str | None = None, *, parent_only: bool = False, limit: int = 50
    ) -> list[dict]:
        clauses = ["user_id = %s"]
        params: list[Any] = [user_id]
        if status:
            clauses.append("status = %s")
            params.append(status)
        if parent_only:
            clauses.append("parent_task_id IS NULL")
        params.append(limit)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT id, session_id, parent_task_id, depends_on, title, description,
                           owner_role, status, priority, repo_path, branch, blocker_reason,
                           artifact_refs, created_at, updated_at,
                           stage, callback_on_complete, evidence_json, meta_json
                    FROM tasks WHERE {' AND '.join(clauses)}
                    ORDER BY priority ASC, created_at DESC LIMIT %s
                    """,
                    params,
                )
                rows = await cur.fetchall()
        return [self._task_row(r) for r in rows]

    @staticmethod
    def _task_row(r) -> dict[str, Any]:
        return {
            "id": r[0], "session_id": r[1], "parent_task_id": r[2], "depends_on": r[3] or [],
            "title": r[4], "description": r[5], "owner_role": r[6], "status": r[7],
            "priority": r[8], "repo_path": r[9], "branch": r[10], "blocker_reason": r[11],
            "artifact_refs": r[12] or [],
            "created_at": r[13].isoformat() if r[13] else None,
            "updated_at": r[14].isoformat() if r[14] else None,
            "stage": r[15] if len(r) > 15 and r[15] else "intake",
            "callback_on_complete": bool(r[16]) if len(r) > 16 else True,
            "evidence_json": (r[17] or {}) if len(r) > 17 else {},
            "meta_json": (r[18] or {}) if len(r) > 18 else {},
        }

    async def get_task(self, user_id: str, task_id: str) -> dict | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, session_id, parent_task_id, depends_on, title, description,
                           owner_role, status, priority, repo_path, branch, blocker_reason,
                           artifact_refs, created_at, updated_at,
                           stage, callback_on_complete, evidence_json, meta_json
                    FROM tasks WHERE id = %s AND user_id = %s
                    """,
                    (task_id, user_id),
                )
                row = await cur.fetchone()
                if not row:
                    return None
                task = self._task_row(row)
                await cur.execute(
                    """
                    SELECT id, event_type, actor_role, payload, trace_id, created_at
                    FROM task_events WHERE task_id = %s ORDER BY created_at ASC LIMIT 120
                    """,
                    (task_id,),
                )
                task["events"] = [
                    {
                        "id": e[0], "event_type": e[1], "actor_role": e[2],
                        "payload": e[3] or {}, "trace_id": e[4],
                        "created_at": e[5].isoformat() if e[5] else None,
                    }
                    for e in await cur.fetchall()
                ]
                await cur.execute(
                    """
                    SELECT id, session_id, parent_task_id, depends_on, title, description,
                           owner_role, status, priority, repo_path, branch, blocker_reason,
                           artifact_refs, created_at, updated_at,
                           stage, callback_on_complete, evidence_json, meta_json
                    FROM tasks WHERE parent_task_id = %s AND user_id = %s ORDER BY created_at ASC
                    """,
                    (task_id, user_id),
                )
                task["children"] = [self._task_row(c) for c in await cur.fetchall()]
                await cur.execute(
                    """
                    SELECT id, agent_role, stage, verdict, title, summary, markdown_path, created_at
                    FROM work_reports WHERE task_id = %s AND user_id = %s ORDER BY created_at ASC
                    """,
                    (task_id, user_id),
                )
                task["reports"] = [
                    {
                        "id": rep[0], "agent_role": rep[1], "stage": rep[2], "verdict": rep[3],
                        "title": rep[4], "summary": rep[5], "markdown_path": rep[6],
                        "created_at": rep[7].isoformat() if rep[7] else None,
                    }
                    for rep in await cur.fetchall()
                ]
                await cur.execute(
                    """
                    SELECT id, from_role, to_role, round_num, kind, question, evidence_json,
                           decision, resolution, created_at, resolved_at
                    FROM escalation_tickets WHERE task_id = %s AND user_id = %s ORDER BY created_at ASC
                    """,
                    (task_id, user_id),
                )
                task["escalations"] = [
                    {
                        "id": ex[0], "from_role": ex[1], "to_role": ex[2], "round_num": ex[3],
                        "kind": ex[4], "question": ex[5], "evidence_json": ex[6] or {},
                        "decision": ex[7], "resolution": ex[8] or "",
                        "created_at": ex[9].isoformat() if ex[9] else None,
                        "resolved_at": ex[10].isoformat() if ex[10] else None,
                    }
                    for ex in await cur.fetchall()
                ]
                return task

    async def requeue_orphaned_running_tasks(self) -> list[str]:
        """Reset parent tasks left in 'running' after a crash/SIGKILL back to 'queued'."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE tasks
                    SET status = 'queued', blocker_reason = NULL, updated_at = NOW()
                    WHERE status = 'running' AND parent_task_id IS NULL
                    RETURNING id
                    """
                )
                ids = [r[0] for r in await cur.fetchall()]
        for tid in ids:
            try:
                await self.add_task_event(tid, "recovered_after_restart", "pm_supervisor", {"reason": "orchestrator_startup"})
            except Exception:
                pass
        return ids

    async def compute_task_eta(self, user_id: str, task_id: str) -> dict[str, Any] | None:
        """Compute live ETA, remaining stages, and stall detection from DB + recent otel_spans."""
        from datetime import datetime, timezone

        task = await self.get_task(user_id, task_id)
        if not task:
            return None
        stage_order = ["intake", "planning", "architecture", "coding", "deploying", "qa", "ceo_review", "done"]
        cur_stage = task.get("stage") or "intake"
        if cur_stage in ("done", "cancelled"):
            return {"task_id": task_id, "status": task["status"], "stage": cur_stage, "eta_minutes": 0, "stalled": False, "remaining_stages": []}
        try:
            idx = stage_order.index(cur_stage)
        except ValueError:
            idx = 0
        remaining = stage_order[idx:-1]  # exclude 'done'
        # Estimate ~2-3 LLM steps per remaining stage using recent orchestrator latency (clamped).
        avg_step_sec = 8.0
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT AVG(duration_ms) FROM otel_spans
                    WHERE service = 'agent-orchestrator' AND name = 'freellmapi.chat'
                      AND created_at >= NOW() - INTERVAL '2 hours'
                    """
                )
                row = await cur.fetchone()
                if row and row[0]:
                    avg_step_sec = max(3.0, min(45.0, float(row[0]) / 1000.0))
        est_steps = max(1, len(remaining) * 2)
        eta_min = max(1, round((est_steps * avg_step_sec) / 60.0))
        stalled = False
        idle_sec = 0
        upd = task.get("updated_at")
        if upd and task["status"] == "running":
            try:
                upd_dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
                idle_sec = int((datetime.now(timezone.utc) - upd_dt).total_seconds())
                stalled = idle_sec > 180
            except ValueError:
                pass
        reports = task.get("reports") or []
        return {
            "task_id": task_id,
            "title": task["title"],
            "status": task["status"],
            "stage": cur_stage,
            "owner_role": task["owner_role"],
            "blocker_reason": task.get("blocker_reason") or "",
            "remaining_stages": remaining,
            "avg_llm_step_sec": round(avg_step_sec, 1),
            "eta_minutes": eta_min,
            "idle_sec": idle_sec,
            "stalled": stalled,
            "last_report": (reports[-1]["summary"][:300] if reports else ""),
            "last_verdict": (reports[-1]["verdict"] if reports else ""),
        }

    async def claim_next_task(self) -> dict | None:
        """Atomically claim one queued parent task using SELECT ... FOR UPDATE SKIP LOCKED."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    WITH candidate AS (
                        SELECT id FROM tasks
                        WHERE status = 'queued' AND parent_task_id IS NULL
                        ORDER BY priority ASC, created_at ASC
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1
                    )
                    UPDATE tasks t
                    SET status = 'running', updated_at = NOW()
                    FROM candidate c
                    WHERE t.id = c.id
                    RETURNING t.id, t.session_id, t.parent_task_id, t.depends_on, t.title,
                              t.description, t.owner_role, t.status, t.priority, t.repo_path,
                              t.branch, t.blocker_reason, t.artifact_refs, t.created_at,
                              t.updated_at, t.stage, t.callback_on_complete,
                              t.evidence_json, t.meta_json, t.user_id
                    """
                )
                row = await cur.fetchone()
                if not row:
                    return None
                task = self._task_row(row[:19])
                task["user_id"] = row[19]
                return task

    async def update_task_status(
        self,
        task_id: str,
        status: str,
        *,
        user_id: str | None = None,
        owner_role: str | None = None,
        blocker_reason: str | None = None,
        branch: str | None = None,
        stage: str | None = None,
        evidence_patch: dict[str, Any] | None = None,
        meta_patch: dict[str, Any] | None = None,
    ) -> None:
        from psycopg.types.json import Jsonb

        sets = ["status = %s", "updated_at = NOW()"]
        params: list[Any] = [status]
        if owner_role is not None:
            sets.append("owner_role = %s")
            params.append(owner_role)
        if blocker_reason is not None:
            sets.append("blocker_reason = %s")
            params.append(blocker_reason)
        elif status == "queued":
            sets.append("blocker_reason = NULL")
        if branch is not None:
            sets.append("branch = %s")
            params.append(branch)
        if stage is not None:
            sets.append("stage = %s")
            params.append(stage)
        if evidence_patch:
            sets.append("evidence_json = COALESCE(evidence_json, '{}'::jsonb) || %s::jsonb")
            params.append(Jsonb(redact_dict(evidence_patch)))
        if meta_patch:
            sets.append("meta_json = COALESCE(meta_json, '{}'::jsonb) || %s::jsonb")
            params.append(Jsonb(redact_dict(meta_patch)))
        where = "id = %s"
        params.append(task_id)
        if user_id is not None:
            where += " AND user_id = %s"
            params.append(user_id)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE {where}", params)

    async def update_task_details(
        self,
        user_id: str,
        task_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        repo_path: str | None = None,
        instructions: str | None = None,
        status: str | None = None,
        reset_to_intake: bool = False,
    ) -> dict[str, Any] | None:
        """Update an existing parent task in place (prevents duplicate task creation)."""
        from psycopg.types.json import Jsonb

        sets = ["updated_at = NOW()"]
        params: list[Any] = []
        if title is not None and title.strip():
            sets.append("title = %s")
            params.append(title.strip()[:240])
        if description is not None and description.strip():
            sets.append("description = %s")
            params.append(description.strip()[:8000])
        if repo_path is not None and repo_path.strip():
            sets.append("repo_path = %s")
            params.append(repo_path.strip()[:64])
        if instructions is not None and instructions.strip():
            sets.append("meta_json = COALESCE(meta_json, '{}'::jsonb) || %s::jsonb")
            params.append(Jsonb({"boss_instructions": instructions.strip()[:1200]}))
        clear_blocker = False
        if status is not None:
            sets.append("status = %s")
            params.append(status)
            if status == "queued":
                clear_blocker = True
        if reset_to_intake:
            sets.append("owner_role = 'ceo'")
            sets.append("stage = 'intake'")
            clear_blocker = True
        if clear_blocker:
            sets.append("blocker_reason = NULL")
        params.extend([task_id, user_id])
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"UPDATE tasks SET {', '.join(sets)} WHERE id = %s AND user_id = %s RETURNING id",
                    params,
                )
                row = await cur.fetchone()
        if not row:
            return None
        return await self.get_task(user_id, task_id)

    async def find_recent_similar_task(
        self, user_id: str, slug: str, title: str, *, exclude_statuses: tuple[str, ...] = ("cancelled", "done")
    ) -> dict[str, Any] | None:
        """Find an active parent task with matching slug or high title word overlap."""
        import re as _re

        stop = {"a", "an", "the", "create", "build", "make", "file", "app", "application", "for", "with", "and", "to", "in", "of"}
        want = {w for w in _re.findall(r"[a-z0-9]+", (title or "").lower()) if w not in stop and len(w) > 1}
        active = await self.list_tasks(user_id, parent_only=True, limit=25)
        for t in active:
            if t["status"] in exclude_statuses:
                continue
            if slug and (t.get("repo_path") or "").lower() == slug.lower():
                return t
            have = {w for w in _re.findall(r"[a-z0-9]+", (t.get("title") or "").lower()) if w not in stop and len(w) > 1}
            if want and have:
                overlap = len(want & have) / max(1, min(len(want), len(have)))
                if overlap >= 0.75:
                    return t
        return None

    # --- Phase F: work reports, escalation tickets, previews, call history ---
    async def add_work_report(
        self,
        *,
        user_id: str,
        task_id: str | None,
        project_key: str,
        agent_role: str,
        stage: str,
        verdict: str,
        title: str,
        summary: str,
        markdown_path: str | None = None,
        also_embed_memory: bool = True,
    ) -> str:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO work_reports (
                        user_id, task_id, project_key, agent_role, stage,
                        verdict, title, summary, markdown_path
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    RETURNING id
                    """,
                    (user_id, task_id, project_key, agent_role, stage, verdict, title, summary, markdown_path),
                )
                rep_id = (await cur.fetchone())[0]
        if also_embed_memory:
            try:
                await self.upsert_memory(
                    user_id=user_id,
                    project_key=project_key,
                    kind="report",
                    title=f"[{agent_role}/{verdict}] {title}"[:180],
                    content=summary[:1200],
                    pinned=False,
                    source_task_id=task_id,
                )
            except Exception as exc:
                log.warning("Failed to embed work report memory: %s", type(exc).__name__)
        return rep_id

    async def list_work_reports(
        self, user_id: str, *, task_id: str | None = None, project_key: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        clauses = ["user_id = %s"]
        params: list[Any] = [user_id]
        if task_id:
            clauses.append("task_id = %s")
            params.append(task_id)
        if project_key:
            clauses.append("project_key = %s")
            params.append(project_key)
        params.append(limit)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT id, task_id, project_key, agent_role, stage, verdict,
                           title, summary, markdown_path, created_at
                    FROM work_reports WHERE {' AND '.join(clauses)}
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    params,
                )
                rows = await cur.fetchall()
        return [
            {
                "id": r[0], "task_id": r[1], "project_key": r[2], "agent_role": r[3],
                "stage": r[4], "verdict": r[5], "title": r[6], "summary": r[7],
                "markdown_path": r[8], "created_at": r[9].isoformat() if r[9] else None,
            }
            for r in rows
        ]

    async def create_escalation(
        self,
        *,
        user_id: str,
        task_id: str | None,
        from_role: str,
        to_role: str,
        kind: str,
        question: str,
        round_num: int = 1,
        evidence_json: dict[str, Any] | None = None,
    ) -> str:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO escalation_tickets (
                        user_id, task_id, from_role, to_role, round_num, kind, question, evidence_json
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    RETURNING id
                    """,
                    (
                        user_id, task_id, from_role, to_role, int(round_num),
                        kind, question[:1500], Jsonb(redact_dict(evidence_json)),
                    ),
                )
                return (await cur.fetchone())[0]

    async def resolve_escalation(
        self, esc_id: str, *, decision: str, resolution: str, user_id: str | None = None
    ) -> None:
        where = "id = %s"
        params: list[Any] = [decision, resolution[:1500], esc_id]
        if user_id:
            where += " AND user_id = %s"
            params.append(user_id)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"UPDATE escalation_tickets SET decision = %s, resolution = %s, resolved_at = NOW() WHERE {where}",
                    params,
                )

    async def list_escalations(
        self, user_id: str, *, task_id: str | None = None, decision: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        clauses = ["user_id = %s"]
        params: list[Any] = [user_id]
        if task_id:
            clauses.append("task_id = %s")
            params.append(task_id)
        if decision:
            clauses.append("decision = %s")
            params.append(decision)
        params.append(limit)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT id, task_id, from_role, to_role, round_num, kind, question,
                           evidence_json, decision, resolution, created_at, resolved_at
                    FROM escalation_tickets WHERE {' AND '.join(clauses)}
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    params,
                )
                rows = await cur.fetchall()
        return [
            {
                "id": r[0], "task_id": r[1], "from_role": r[2], "to_role": r[3],
                "round_num": r[4], "kind": r[5], "question": r[6], "evidence_json": r[7] or {},
                "decision": r[8], "resolution": r[9] or "",
                "created_at": r[10].isoformat() if r[10] else None,
                "resolved_at": r[11].isoformat() if r[11] else None,
            }
            for r in rows
        ]

    async def upsert_preview(
        self,
        *,
        slug: str,
        user_id: str,
        task_id: str | None,
        mode: str,
        port: int | None,
        pid: int | None,
        entry_dir: str,
        command: str | None,
        access_token_sha256: str | None,
        public_url: str,
        github_url: str | None = None,
        status: str = "active",
        expires_at=None,
    ) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO app_previews (
                        slug, user_id, task_id, mode, port, pid, entry_dir, command,
                        access_token_sha256, public_url, github_url, status, expires_at, updated_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW())
                    ON CONFLICT (slug) DO UPDATE SET
                        mode = EXCLUDED.mode,
                        port = EXCLUDED.port,
                        pid = EXCLUDED.pid,
                        entry_dir = EXCLUDED.entry_dir,
                        command = EXCLUDED.command,
                        access_token_sha256 = EXCLUDED.access_token_sha256,
                        public_url = EXCLUDED.public_url,
                        github_url = COALESCE(EXCLUDED.github_url, app_previews.github_url),
                        status = EXCLUDED.status,
                        expires_at = EXCLUDED.expires_at,
                        updated_at = NOW()
                    """,
                    (
                        slug, user_id, task_id, mode, port, pid, entry_dir, command,
                        access_token_sha256, public_url, github_url, status, expires_at,
                    ),
                )

    async def get_preview(self, slug: str, user_id: str | None = None) -> dict[str, Any] | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if user_id:
                    await cur.execute(
                        """
                        SELECT slug, user_id, task_id, mode, port, pid, entry_dir, command,
                               access_token_sha256, public_url, github_url, status, expires_at,
                               created_at, updated_at
                        FROM app_previews WHERE slug = %s AND user_id = %s
                        """,
                        (slug, user_id),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT slug, user_id, task_id, mode, port, pid, entry_dir, command,
                               access_token_sha256, public_url, github_url, status, expires_at,
                               created_at, updated_at
                        FROM app_previews WHERE slug = %s
                        """,
                        (slug,),
                    )
                r = await cur.fetchone()
        if not r:
            return None
        return {
            "slug": r[0], "user_id": r[1], "task_id": r[2], "mode": r[3],
            "port": r[4], "pid": r[5], "entry_dir": r[6], "command": r[7],
            "access_token_sha256": r[8], "public_url": r[9], "github_url": r[10],
            "status": r[11],
            "expires_at": r[12].isoformat() if r[12] else None,
            "created_at": r[13].isoformat() if r[13] else None,
            "updated_at": r[14].isoformat() if r[14] else None,
        }

    async def list_previews(self, user_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = %s")
            params.append(user_id)
        if status:
            clauses.append("status = %s")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT slug, user_id, task_id, mode, port, pid, entry_dir,
                           public_url, github_url, status, expires_at, created_at, updated_at
                    FROM app_previews {where}
                    ORDER BY updated_at DESC LIMIT 50
                    """,
                    params,
                )
                rows = await cur.fetchall()
        return [
            {
                "slug": r[0], "user_id": r[1], "task_id": r[2], "mode": r[3],
                "port": r[4], "pid": r[5], "entry_dir": r[6],
                "public_url": r[7], "github_url": r[8], "status": r[9],
                "expires_at": r[10].isoformat() if r[10] else None,
                "created_at": r[11].isoformat() if r[11] else None,
                "updated_at": r[12].isoformat() if r[12] else None,
            }
            for r in rows
        ]

    async def stop_preview_record(self, slug: str, status: str = "stopped") -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE app_previews SET status = %s, pid = NULL, updated_at = NOW() WHERE slug = %s",
                    (status, slug),
                )

    async def list_expired_previews(self) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT slug, port, pid, mode FROM app_previews
                    WHERE status = 'active' AND expires_at IS NOT NULL AND expires_at <= NOW()
                    """
                )
                return [{"slug": r[0], "port": r[1], "pid": r[2], "mode": r[3]} for r in await cur.fetchall()]

    async def list_callbacks(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT call_id, task_id, direction, reason, urgency, room_name,
                           push_status, summary_preview, outcome, duration_sec,
                           created_at, answered_at, ended_at
                    FROM callback_audit_logs
                    WHERE user_id = %s
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    (user_id, limit),
                )
                rows = await cur.fetchall()
        return [
            {
                "call_id": r[0], "task_id": r[1], "direction": r[2], "reason": r[3],
                "urgency": r[4], "room_name": r[5], "push_status": r[6],
                "summary_preview": r[7] or "", "outcome": r[8], "duration_sec": r[9],
                "created_at": r[10].isoformat() if r[10] else None,
                "answered_at": r[11].isoformat() if r[11] else None,
                "ended_at": r[12].isoformat() if r[12] else None,
            }
            for r in rows
        ]

    async def add_task_event(
        self, task_id: str, event_type: str, actor_role: str, payload: dict | None = None, trace_id: str | None = None
    ) -> None:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO task_events (task_id, event_type, actor_role, payload, trace_id)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (task_id, event_type, actor_role, Jsonb(redact_dict(payload)), trace_id),
                )

    async def create_approval(
        self,
        *,
        approval_id: str,
        user_id: str,
        app: str,
        tool: str,
        arguments: dict | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
    ) -> bool:
        """Idempotently insert a pending approval (returns True if newly created)."""
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO approvals (id, user_id, session_id, task_id, call_id, app, tool, args_redacted, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending')
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (approval_id, user_id, session_id, task_id, call_id, app, tool, Jsonb(redact_dict(arguments))),
                )
                return bool(cur.rowcount)

    async def list_approvals(self, user_id: str, status: str = "pending") -> list[dict]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, session_id, task_id, app, tool, args_redacted, status, decided_via, created_at
                    FROM approvals WHERE user_id = %s AND status = %s
                    ORDER BY created_at DESC LIMIT 50
                    """,
                    (user_id, status),
                )
                rows = await cur.fetchall()
        return [
            {
                "id": r[0], "session_id": r[1], "task_id": r[2], "app": r[3], "tool": r[4],
                "args_redacted": r[5] or {}, "status": r[6], "decided_via": r[7],
                "created_at": r[8].isoformat() if r[8] else None,
            }
            for r in rows
        ]

    async def get_approval(self, user_id: str, approval_id: str) -> dict | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, session_id, task_id, call_id, app, tool, args_redacted, status
                    FROM approvals WHERE id = %s AND user_id = %s
                    """,
                    (approval_id, user_id),
                )
                r = await cur.fetchone()
        if not r:
            return None
        return {
            "id": r[0], "session_id": r[1], "task_id": r[2], "call_id": r[3],
            "app": r[4], "tool": r[5], "args_redacted": r[6] or {}, "status": r[7],
        }

    async def resolve_approval(self, user_id: str, approval_id: str, approve: bool, decided_via: str = "http") -> None:
        status = "approved" if approve else "declined"
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE approvals SET status = %s, decided_via = %s, decided_at = NOW()
                    WHERE id = %s AND user_id = %s AND status = 'pending'
                    """,
                    (status, decided_via, approval_id, user_id),
                )

    async def list_sessions_needing_summary(self, limit: int = 10) -> list[tuple[str, str, dict]]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, user_id, state FROM sessions
                    WHERE jsonb_array_length(COALESCE(state->'messages', '[]'::jsonb)) >= 12
                      AND summary = ''
                    ORDER BY updated_at DESC LIMIT %s
                    """,
                    (limit,),
                )
                rows = await cur.fetchall()
        return [(r[0], r[1], r[2] if isinstance(r[2], dict) else json.loads(r[2])) for r in rows]


def build_store(settings) -> BaseStore:
    if settings.storage_backend == "postgres":
        return PostgresStore(settings.postgres_dsn, settings.vault_key)
    return SqliteStore(settings.db_path, settings.vault_key)


Store = SqliteStore
