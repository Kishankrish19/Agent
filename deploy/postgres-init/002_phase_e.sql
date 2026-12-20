-- Idempotent Phase E schema additions (safe to run repeatedly on live PostgreSQL 16).
ALTER TABLE device_tokens
    ADD COLUMN IF NOT EXISTS device_id     TEXT,
    ADD COLUMN IF NOT EXISTS token_sha256  TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_device_tokens_user_device
    ON device_tokens (user_id, device_id)
    WHERE device_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_device_tokens_active
    ON device_tokens (user_id, platform)
    WHERE active = TRUE;

ALTER TABLE callback_audit_logs
    ADD COLUMN IF NOT EXISTS retry_count    INTEGER     NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS greeting_text  TEXT,
    ADD COLUMN IF NOT EXISTS decline_reason TEXT,
    ADD COLUMN IF NOT EXISTS expires_at     TIMESTAMPTZ;
