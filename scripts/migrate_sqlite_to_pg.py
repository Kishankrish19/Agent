"""Idempotent migration from SQLite data/agent.db into PostgreSQL 16.

Opens SQLite strictly read-only, preserves VAULT_KEY Fernet ciphertext verbatim,
and never prints secret values.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.store import message_dedupe_key  # noqa: E402


def _read_sqlite(sqlite_path: Path) -> tuple[list[tuple], list[tuple]]:
    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        creds = con.execute("SELECT user_id, app, secret FROM credentials").fetchall() if "credentials" in tables else []
        sessions = con.execute("SELECT id, user_id, state, updated FROM sessions").fetchall() if "sessions" in tables else []
        return creds, sessions
    finally:
        con.close()


def _extract_backfill_messages(sessions: list[tuple]) -> list[tuple]:
    rows = []
    for session_id, user_id, state_raw, _updated in sessions:
        state = json.loads(state_raw)
        for idx, msg in enumerate(state.get("messages") or []):
            role = msg.get("role")
            content = msg.get("content")
            if role not in ("user", "assistant") or not content:
                continue
            dedupe = message_dedupe_key(session_id, idx, role, content)
            speaker = "mobile_owner" if role == "user" else "agent"
            rows.append((session_id, user_id, dedupe, role, speaker, content))
    return rows


def _verify_decrypt_count(fernet: Fernet, cred_rows: list[tuple]) -> tuple[int, int]:
    ok = failed = 0
    for _user, _app, secret in cred_rows:
        try:
            json.loads(fernet.decrypt(bytes(secret)))
            ok += 1
        except (InvalidToken, ValueError, TypeError):
            failed += 1
    return ok, failed


def _run_synthetic_vault_probe(cur, fernet: Fernet) -> bool:
    """Prove Fernet BYTEA encrypt -> insert -> read -> decrypt round-trip inside a rolled-back savepoint."""
    probe_user = "__vault_probe__"
    probe_app = "__probe__"
    sentinel = {"probe": True, "ok": 1}
    ciphertext = bytes(fernet.encrypt(json.dumps(sentinel).encode("utf-8")))
    cur.execute("SAVEPOINT vault_probe")
    try:
        cur.execute(
            "INSERT INTO credentials (user_id, app, secret) VALUES (%s, %s, %s)",
            (probe_user, probe_app, ciphertext),
        )
        cur.execute(
            "SELECT secret FROM credentials WHERE user_id = %s AND app = %s",
            (probe_user, probe_app),
        )
        raw = cur.fetchone()[0]
        decoded = json.loads(fernet.decrypt(bytes(raw)))
        return decoded == sentinel
    finally:
        cur.execute("ROLLBACK TO SAVEPOINT vault_probe")
        cur.execute("RELEASE SAVEPOINT vault_probe")


def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Migrate SQLite agent.db into PostgreSQL 16")
    parser.add_argument("--sqlite-path", default=str(ROOT / "data" / "agent.db"))
    parser.add_argument("--dry-run", action="store_true", help="Inspect SQLite and print planned counts only")
    parser.add_argument("--verify", action="store_true", help="Verify Postgres matches SQLite counts and decryptability")
    args = parser.parse_args()

    sqlite_path = Path(args.sqlite_path)
    if not sqlite_path.exists():
        print(f"ERROR: SQLite DB not found: {sqlite_path}", file=sys.stderr)
        return 1

    vault_key = os.environ.get("VAULT_KEY", "").strip()
    if not vault_key:
        print("ERROR: VAULT_KEY missing in environment/.env", file=sys.stderr)
        return 1
    fernet = Fernet(vault_key.encode())

    creds, sessions = _read_sqlite(sqlite_path)
    messages = _extract_backfill_messages(sessions)
    src_ok, src_fail = _verify_decrypt_count(fernet, creds)
    print(
        f"SQLite source: credentials={len(creds)} (decrypt_ok={src_ok}, decrypt_fail={src_fail}), "
        f"sessions={len(sessions)}, backfill_messages={len(messages)}"
    )
    if src_fail:
        print("ERROR: One or more SQLite credentials failed to decrypt with VAULT_KEY", file=sys.stderr)
        return 2

    if args.dry_run:
        print("DRY RUN complete: no changes written.")
        return 0

    dsn = os.environ.get("POSTGRES_DSN", "").strip()
    if not dsn:
        print("ERROR: POSTGRES_DSN missing in environment/.env", file=sys.stderr)
        return 1

    import psycopg
    from psycopg.types.json import Jsonb

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            if args.verify:
                cur.execute("SELECT user_id, app, secret FROM credentials")
                pg_creds = cur.fetchall()
                pg_ok, pg_fail = _verify_decrypt_count(fernet, pg_creds)
                cur.execute("SELECT COUNT(*) FROM sessions")
                pg_sessions = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM session_messages WHERE dedupe_key IS NOT NULL")
                pg_messages = cur.fetchone()[0]
                probe_ok = _run_synthetic_vault_probe(cur, fernet)
                conn.rollback()
                print(
                    f"PostgreSQL verify: credentials={len(pg_creds)} (decrypt_ok={pg_ok}, decrypt_fail={pg_fail}), "
                    f"sessions={pg_sessions}, backfilled_messages={pg_messages}, synthetic_vault_probe={probe_ok}"
                )
                ok = (
                    pg_fail == 0
                    and len(pg_creds) >= len(creds)
                    and pg_sessions >= len(sessions)
                    and pg_messages >= len(messages)
                    and probe_ok
                )
                if not ok:
                    print("VERIFY FAILED", file=sys.stderr)
                    return 3
                print("VERIFY PASSED")
                return 0

            for user_id, app, secret in creds:
                cur.execute(
                    """
                    INSERT INTO credentials (user_id, app, secret, updated_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (user_id, app)
                    DO UPDATE SET secret = EXCLUDED.secret, updated_at = NOW()
                    """,
                    (user_id, app, bytes(secret)),
                )

            for session_id, user_id, state_raw, updated in sessions:
                state_obj = json.loads(state_raw)
                cur.execute(
                    """
                    INSERT INTO sessions (id, user_id, state, created_at, updated_at)
                    VALUES (%s, %s, %s, to_timestamp(%s), to_timestamp(%s))
                    ON CONFLICT (id)
                    DO UPDATE SET state = EXCLUDED.state, updated_at = GREATEST(sessions.updated_at, EXCLUDED.updated_at)
                    """,
                    (session_id, user_id, Jsonb(state_obj), float(updated or 0), float(updated or 0)),
                )

            inserted_msgs = 0
            for session_id, user_id, dedupe, role, speaker, content in messages:
                cur.execute(
                    """
                    INSERT INTO session_messages (session_id, user_id, dedupe_key, role, speaker, content)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (dedupe_key) DO NOTHING
                    """,
                    (session_id, user_id, dedupe, role, speaker, content),
                )
                inserted_msgs += cur.rowcount or 0

            probe_ok = _run_synthetic_vault_probe(cur, fernet)
            if not probe_ok:
                conn.rollback()
                print("ERROR: Synthetic Fernet BYTEA probe failed", file=sys.stderr)
                return 4

        conn.commit()
        print(
            f"MIGRATION COMPLETE: credentials={len(creds)}, sessions={len(sessions)}, "
            f"messages_inserted={inserted_msgs}, synthetic_vault_probe={probe_ok}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
