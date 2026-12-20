-- Phase B schema for Agent Hub (PostgreSQL 16)
-- Note: LangGraph checkpoint tables are created by AsyncPostgresSaver.setup() in Phase C.
-- Note: pgvector extension stays disabled until semantic embeddings are enabled.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Encrypted app credentials (exact Fernet VAULT_KEY ciphertext migrated from SQLite BLOB)
CREATE TABLE IF NOT EXISTS credentials (
    user_id     TEXT        NOT NULL,
    app         TEXT        NOT NULL,
    secret      BYTEA       NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, app)
);

-- 2. Agent sessions (backwards-compatible with agent-hub Store state JSON)
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT        PRIMARY KEY,
    user_id     TEXT        NOT NULL,
    state       JSONB       NOT NULL DEFAULT '{}'::jsonb,
    summary     TEXT        NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sessions_user_updated ON sessions (user_id, updated_at DESC);

-- 3. Durable turn-level transcripts (voice + text, barge-in aware)
CREATE TABLE IF NOT EXISTS session_messages (
    id                  BIGSERIAL   PRIMARY KEY,
    session_id          TEXT        NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_id             TEXT        NOT NULL,
    dedupe_key          TEXT        UNIQUE,
    call_id             TEXT,
    turn_epoch          INTEGER,
    role                TEXT        NOT NULL,
    speaker             TEXT,
    content             TEXT        NOT NULL,
    intended_text       TEXT,
    barge_in_truncated  BOOLEAN     NOT NULL DEFAULT FALSE,
    stt_confidence      REAL,
    model_used          TEXT,
    latency_ms          INTEGER,
    trace_id            TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_session_messages_sess_ts ON session_messages (session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_session_messages_call ON session_messages (call_id, turn_epoch);

-- 4. Multi-agent software company task DAG
CREATE TABLE IF NOT EXISTS tasks (
    id              TEXT        PRIMARY KEY DEFAULT ('t_' || encode(gen_random_bytes(8), 'hex')),
    user_id         TEXT        NOT NULL,
    session_id      TEXT        REFERENCES sessions(id) ON DELETE SET NULL,
    parent_task_id  TEXT        REFERENCES tasks(id) ON DELETE SET NULL,
    depends_on      JSONB       NOT NULL DEFAULT '[]'::jsonb,
    title           TEXT        NOT NULL,
    description     TEXT        NOT NULL DEFAULT '',
    owner_role      TEXT        NOT NULL DEFAULT 'supervisor',
    status          TEXT        NOT NULL DEFAULT 'queued',
    priority        SMALLINT    NOT NULL DEFAULT 5,
    repo_path       TEXT,
    branch          TEXT,
    blocker_reason  TEXT,
    artifact_refs   JSONB       NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_tasks_user_status ON tasks (user_id, status, priority, created_at);

CREATE TABLE IF NOT EXISTS task_events (
    id          BIGSERIAL   PRIMARY KEY,
    task_id     TEXT        NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    event_type  TEXT        NOT NULL,
    actor_role  TEXT        NOT NULL,
    payload     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    trace_id    TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_task_events_task_ts ON task_events (task_id, created_at);

-- 5. Shared-context memory (PostgreSQL FTS first; optional pgvector column added later)
CREATE TABLE IF NOT EXISTS shared_memories (
    id              TEXT        PRIMARY KEY DEFAULT ('m_' || encode(gen_random_bytes(8), 'hex')),
    user_id         TEXT        NOT NULL,
    project_key     TEXT        NOT NULL DEFAULT 'global',
    kind            TEXT        NOT NULL,
    title           TEXT        NOT NULL,
    content         TEXT        NOT NULL,
    pinned          BOOLEAN     NOT NULL DEFAULT FALSE,
    source_task_id  TEXT        REFERENCES tasks(id) ON DELETE SET NULL,
    tsv             TSVECTOR    GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
    ) STORED,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_shared_memories_fts ON shared_memories USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_shared_memories_scope ON shared_memories (user_id, project_key, pinned);

-- 6. Durable approvals (linked to LangGraph interrupt checkpoints & voice calls)
CREATE TABLE IF NOT EXISTS approvals (
    id              TEXT        PRIMARY KEY DEFAULT ('ap_' || encode(gen_random_bytes(8), 'hex')),
    user_id         TEXT        NOT NULL,
    session_id      TEXT        REFERENCES sessions(id) ON DELETE SET NULL,
    task_id         TEXT        REFERENCES tasks(id) ON DELETE SET NULL,
    call_id         TEXT,
    app             TEXT        NOT NULL,
    tool            TEXT        NOT NULL,
    args_redacted   JSONB       NOT NULL DEFAULT '{}'::jsonb,
    status          TEXT        NOT NULL DEFAULT 'pending',
    decided_via     TEXT,
    decided_at      TIMESTAMPTZ,
    expires_at      TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_approvals_pending ON approvals (user_id, status, created_at);

-- 7. Autonomous outbound/inbound call audit log
CREATE TABLE IF NOT EXISTS callback_audit_logs (
    id               BIGSERIAL   PRIMARY KEY,
    call_id          TEXT        NOT NULL UNIQUE,
    user_id          TEXT        NOT NULL,
    task_id          TEXT        REFERENCES tasks(id) ON DELETE SET NULL,
    direction        TEXT        NOT NULL,
    reason           TEXT        NOT NULL,
    urgency          TEXT        NOT NULL DEFAULT 'normal',
    room_name        TEXT        NOT NULL,
    push_channel     TEXT,
    push_status      TEXT,
    summary_preview  TEXT,
    ring_started_at  TIMESTAMPTZ,
    answered_at      TIMESTAMPTZ,
    ended_at         TIMESTAMPTZ,
    duration_sec     INTEGER,
    outcome          TEXT        NOT NULL DEFAULT 'initiated',
    error_detail     TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_callback_audit_user_ts ON callback_audit_logs (user_id, created_at DESC);

-- 8. Tool / MCP execution audit log
CREATE TABLE IF NOT EXISTS tool_audit_logs (
    id             BIGSERIAL   PRIMARY KEY,
    trace_id       TEXT,
    session_id     TEXT,
    task_id        TEXT,
    user_id        TEXT        NOT NULL,
    agent_role     TEXT        NOT NULL DEFAULT 'agent',
    app            TEXT        NOT NULL,
    tool           TEXT        NOT NULL,
    args_redacted  JSONB       NOT NULL DEFAULT '{}'::jsonb,
    ok             BOOLEAN     NOT NULL,
    duration_ms    INTEGER,
    approval_id    TEXT        REFERENCES approvals(id) ON DELETE SET NULL,
    error_excerpt  TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_tool_audit_ts ON tool_audit_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tool_audit_trace ON tool_audit_logs (trace_id);

-- 9. Registered mobile device push tokens (encrypted with VAULT_KEY Fernet)
CREATE TABLE IF NOT EXISTS device_tokens (
    id              TEXT        PRIMARY KEY DEFAULT ('dev_' || encode(gen_random_bytes(8), 'hex')),
    user_id         TEXT        NOT NULL,
    platform        TEXT        NOT NULL,
    push_token_enc  BYTEA       NOT NULL,
    device_label    TEXT,
    active          BOOLEAN     NOT NULL DEFAULT TRUE,
    last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 10. Lightweight local OTel span sink (used when OBS_EXPORTER=postgres)
CREATE TABLE IF NOT EXISTS otel_spans (
    id              BIGSERIAL   PRIMARY KEY,
    trace_id        TEXT        NOT NULL,
    span_id         TEXT        NOT NULL,
    parent_span_id  TEXT,
    name            TEXT        NOT NULL,
    service         TEXT        NOT NULL,
    status          TEXT        NOT NULL,
    start_time_ns   BIGINT      NOT NULL,
    duration_ms     REAL        NOT NULL,
    attributes      JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_otel_spans_trace ON otel_spans (trace_id);
CREATE INDEX IF NOT EXISTS idx_otel_spans_ts ON otel_spans (created_at DESC);
