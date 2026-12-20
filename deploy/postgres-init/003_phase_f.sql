-- Phase F schema: hierarchical company workflow, work reports, escalation tickets,
-- preview hosting registry, and hybrid RAG (pgvector 384-dim + FTS).
-- Fully idempotent: safe to apply multiple times.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Extend tasks with chain-of-command stage, callback preference, evidence, and metadata.
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS stage                TEXT    NOT NULL DEFAULT 'intake';
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS callback_on_complete BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS evidence_json        JSONB   NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS meta_json            JSONB   NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_tasks_parent ON tasks (parent_task_id);
CREATE INDEX IF NOT EXISTS idx_tasks_user_stage ON tasks (user_id, stage, updated_at DESC);

-- 2. Enable 384-dim pgvector embeddings on shared_memories (BAAI/bge-small-en-v1.5).
ALTER TABLE shared_memories ADD COLUMN IF NOT EXISTS embedding vector(384);
CREATE INDEX IF NOT EXISTS idx_shared_memories_vec
    ON shared_memories USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 3. Durable per-agent work reports (markdown mirrored to workspaces/_reports/<task_id>/).
CREATE TABLE IF NOT EXISTS work_reports (
    id              TEXT        PRIMARY KEY DEFAULT ('rep_' || encode(gen_random_bytes(8), 'hex')),
    user_id         TEXT        NOT NULL,
    task_id         TEXT        REFERENCES tasks(id) ON DELETE CASCADE,
    project_key     TEXT        NOT NULL DEFAULT 'global',
    agent_role      TEXT        NOT NULL,
    stage           TEXT        NOT NULL DEFAULT '',
    verdict         TEXT        NOT NULL DEFAULT 'info',
    title           TEXT        NOT NULL,
    summary         TEXT        NOT NULL,
    markdown_path   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_work_reports_task ON work_reports (task_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_work_reports_user_ts ON work_reports (user_id, created_at DESC);

-- 4. Internal chain-of-command escalation tickets (Dev -> Manager -> CEO -> Boss).
CREATE TABLE IF NOT EXISTS escalation_tickets (
    id              TEXT        PRIMARY KEY DEFAULT ('esc_' || encode(gen_random_bytes(8), 'hex')),
    user_id         TEXT        NOT NULL,
    task_id         TEXT        REFERENCES tasks(id) ON DELETE CASCADE,
    from_role       TEXT        NOT NULL,
    to_role         TEXT        NOT NULL,
    round_num       SMALLINT    NOT NULL DEFAULT 1,
    kind            TEXT        NOT NULL DEFAULT 'doubt',
    question        TEXT        NOT NULL,
    evidence_json   JSONB       NOT NULL DEFAULT '{}'::jsonb,
    decision        TEXT        NOT NULL DEFAULT 'pending',
    resolution      TEXT        NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at     TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_escalations_task ON escalation_tickets (task_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_escalations_user_dec ON escalation_tickets (user_id, decision, created_at DESC);

-- 5. Hosted preview registry (loopback 127.0.0.1:18000-18099 proxied via Caddy /apps/{slug}/).
CREATE TABLE IF NOT EXISTS app_previews (
    slug                TEXT        PRIMARY KEY,
    user_id             TEXT        NOT NULL,
    task_id             TEXT        REFERENCES tasks(id) ON DELETE SET NULL,
    mode                TEXT        NOT NULL DEFAULT 'static',
    port                INTEGER,
    pid                 INTEGER,
    entry_dir           TEXT        NOT NULL,
    command             TEXT,
    access_token_sha256 TEXT,
    public_url          TEXT        NOT NULL,
    github_url          TEXT,
    status              TEXT        NOT NULL DEFAULT 'active',
    expires_at          TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_app_previews_user_status ON app_previews (user_id, status, updated_at DESC);
