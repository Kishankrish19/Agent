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
                      AND kind IN ('preference', 'invariant')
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
                    fts_hits = [
                        {"id": r[0], "project_key": r[1], "kind": r[2], "title": r[3], "content": r[4], "pinned": r[5]}
                        for r in await cur.fetchall()
                    ]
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

    async def list_tasks(self, user_id: str, status: str | None = None, limit: int = 50) -> list[dict]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if status:
                    await cur.execute(
                        """
                        SELECT id, session_id, parent_task_id, depends_on, title, description,
                               owner_role, status, priority, repo_path, branch, blocker_reason,
                               artifact_refs, created_at, updated_at
                        FROM tasks WHERE user_id = %s AND status = %s
                        ORDER BY priority ASC, created_at DESC LIMIT %s
                        """,
                        (user_id, status, limit),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT id, session_id, parent_task_id, depends_on, title, description,
                               owner_role, status, priority, repo_path, branch, blocker_reason,
                               artifact_refs, created_at, updated_at
                        FROM tasks WHERE user_id = %s
                        ORDER BY priority ASC, created_at DESC LIMIT %s
                        """,
                        (user_id, limit),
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
        }

    async def get_task(self, user_id: str, task_id: str) -> dict | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, session_id, parent_task_id, depends_on, title, description,
                           owner_role, status, priority, repo_path, branch, blocker_reason,
                           artifact_refs, created_at, updated_at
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
                    FROM task_events WHERE task_id = %s ORDER BY created_at ASC LIMIT 100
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
                return task

    async def claim_next_task(self) -> dict | None:
        """Atomically claim one queued task using SELECT ... FOR UPDATE SKIP LOCKED."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    WITH candidate AS (
                        SELECT id FROM tasks
                        WHERE status = 'queued'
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
                              t.updated_at, t.user_id
                    """
                )
                row = await cur.fetchone()
                if not row:
                    return None
                task = self._task_row(row[:15])
                task["user_id"] = row[15]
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
    ) -> None:
        sets = ["status = %s", "updated_at = NOW()"]
        params: list[Any] = [status]
        if owner_role is not None:
            sets.append("owner_role = %s")
            params.append(owner_role)
        if blocker_reason is not None:
            sets.append("blocker_reason = %s")
            params.append(blocker_reason)
        if branch is not None:
            sets.append("branch = %s")
            params.append(branch)
        where = "id = %s"
        params.append(task_id)
        if user_id is not None:
            where += " AND user_id = %s"
            params.append(user_id)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE {where}", params)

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
