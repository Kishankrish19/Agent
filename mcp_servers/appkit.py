"""Shared plumbing for your MCP servers: sign in, cache the session, call the API.

A new app server only has to say how to sign in and list its tools.
"""
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation

import httpx
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

CREDENTIALS_META_KEY = "agenthub/credentials"
AUTH_FAILED = "AUTH_FAILED"  # the agent sees this and asks the user to sign in again


def credentials_from(ctx: Context) -> dict:
    meta = ctx.request_context.meta or {}
    creds = meta.get(CREDENTIALS_META_KEY)
    if not creds:
        raise ToolError(f"{AUTH_FAILED}: no sign-in details were supplied")
    return creds


def bearer_login(path: str, token_field: str = "token", body=lambda creds: creds):
    """Login that POSTs JSON and returns a bearer token. token_field may be dotted: data.access_token"""

    async def login(http: httpx.AsyncClient, creds: dict) -> dict:
        response = await http.post(path, json=body(creds))
        if response.status_code in (400, 401, 403):
            raise ToolError(f"{AUTH_FAILED}: the app rejected these sign-in details")
        if response.status_code >= 300:
            raise ToolError(f"Login failed with HTTP {response.status_code}")
        value = response.json()
        for part in token_field.split("."):
            value = value[part]
        return {"Authorization": f"Bearer {value}"}

    return login


def session_cookie_login(cookie_name: str, field: str = "session", pattern: str | None = None):
    """For apps with browser-only sign-in (e.g. Google). The user pastes the session cookie once."""

    async def login(http: httpx.AsyncClient, creds: dict) -> dict:
        value = str(creds.get(field, "")).strip()
        if pattern and not re.fullmatch(pattern, value):
            raise ToolError(f"{AUTH_FAILED}: that does not look like a valid {cookie_name} value")
        return {"Cookie": f"{cookie_name}={value}"}

    return login


def rupees(value) -> str:
    """Turn 250, 250.5 or "250.50" into the text "250.50" without float arithmetic."""
    try:
        amount = Decimal(str(value).strip().replace(",", ""))
    except InvalidOperation:
        raise ToolError(f"{value!r} is not an amount. Use digits like 250 or 250.50")
    if not amount.is_finite() or amount != amount.quantize(Decimal("0.01")):
        raise ToolError(f"{value!r} has more than 2 decimal places or is not a number")
    return f"{amount:.2f}"


def paise_text(paise: int) -> str:
    """Integer paise -> "\u20b91234.50", integer maths only."""
    sign = "-" if paise < 0 else ""
    whole, part = divmod(abs(int(paise)), 100)
    return f"{sign}\u20b9{whole}.{part:02d}"


class AppAPI:
    def __init__(self, base_url: str, login, default_headers: dict | None = None, timeout: float = 30):
        self.http = httpx.AsyncClient(
            base_url=base_url, timeout=timeout,
            headers={"User-Agent": "agent-hub/1.0", **(default_headers or {})},
        )
        self._login = login
        self._sessions: dict[str, dict] = {}  # hash of credentials -> auth headers

    async def request(self, ctx: Context, method: str, path: str, **kwargs):
        creds = credentials_from(ctx)
        key = hashlib.sha256(json.dumps(creds, sort_keys=True).encode()).hexdigest()
        try:
            for attempt in (0, 1):
                headers = self._sessions.get(key)
                fresh = headers is None
                if fresh:
                    headers = self._sessions[key] = await self._login(self.http, creds)
                response = await self.http.request(method, path, headers=headers, **kwargs)
                if response.status_code != 401:
                    break
                self._sessions.pop(key, None)
                if fresh or attempt == 1:  # a brand-new sign-in was refused
                    raise ToolError(f"{AUTH_FAILED}: the app says you are not signed in")
                # an old session expired: sign in once more (a 401 means nothing was changed)
        except httpx.HTTPError as exc:
            raise ToolError(f"Could not reach the app ({type(exc).__name__})") from exc
        if response.status_code >= 400:
            try:
                message = response.json()["error"]
            except (ValueError, KeyError, TypeError):
                message = response.text[:300]
            raise ToolError(f"{message} (HTTP {response.status_code})")
        return response.json() if response.content else {"ok": True}
