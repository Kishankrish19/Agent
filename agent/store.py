"""SQLite storage: encrypted app credentials and chat sessions, separated per user."""
import json
import sqlite3
import time
import uuid
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class Store:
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
            """
        )

    # --- credentials ---------------------------------------------------------
    def set_credentials(self, user: str, app: str, values: dict) -> None:
        secret = self._fernet.encrypt(json.dumps(values).encode())
        with self._db:
            self._db.execute("REPLACE INTO credentials VALUES (?,?,?)", (user, app, secret))

    def get_credentials(self, user: str, app: str) -> dict | None:
        row = self._db.execute(
            "SELECT secret FROM credentials WHERE user_id=? AND app=?", (user, app)
        ).fetchone()
        if not row:
            return None
        try:
            return json.loads(self._fernet.decrypt(row[0]))
        except InvalidToken:  # VAULT_KEY changed
            return None

    def delete_credentials(self, user: str, app: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM credentials WHERE user_id=? AND app=?", (user, app))

    # --- sessions ------------------------------------------------------------
    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def empty_state() -> dict:
        return {"messages": [], "loaded_apps": [], "pending": None, "approved": []}

    def load_session(self, user: str, session_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT state FROM sessions WHERE id=? AND user_id=?", (session_id, user)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def save_session(self, user: str, session_id: str, state: dict) -> None:
        with self._db:
            self._db.execute(
                "REPLACE INTO sessions VALUES (?,?,?,?)",
                (session_id, user, json.dumps(state), time.time()),
            )

    def delete_session(self, user: str, session_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM sessions WHERE id=? AND user_id=?", (session_id, user))
