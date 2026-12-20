"""Zero-bloat Android FCM HTTP v1 client using PyJWT RS256 + httpx (no firebase-admin/grpcio)."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jwt

log = logging.getLogger("agent.callbacks.push")

FCM_SCOPE = "https://www.googleapis.com/auth/firebase.messaging"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
RETRY_DELAYS_SEC = (1.0, 3.0, 8.0)


def build_wake_ring_payload(
    *,
    fcm_token: str,
    call_id: str,
    room_name: str,
    reason: str,
    urgency: str,
    title: str,
    summary_preview: str,
    api_base: str,
    expires_at_epoch: int,
    ttl_sec: int = 45,
) -> dict[str, Any]:
    """Build a high-priority data-only FCM message (no notification block, no secrets/JWTs)."""
    return {
        "message": {
            "token": fcm_token,
            "android": {
                "priority": "HIGH",
                "ttl": f"{int(ttl_sec)}s",
            },
            "data": {
                "v": "1",
                "type": "incoming_call",
                "call_id": call_id,
                "room": room_name,
                "reason": reason,
                "urgency": urgency,
                "title": title[:120],
                "summary_preview": summary_preview[:240],
                "api_base": api_base.rstrip("/"),
                "expires_at": str(int(expires_at_epoch)),
            },
        }
    }


def _extract_fcm_error_code(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error") or {}
        for detail in err.get("details") or []:
            if detail.get("errorCode"):
                return str(detail["errorCode"])
        return str(err.get("status") or "")
    except ValueError:
        return ""


@dataclass
class SendResult:
    ok: bool
    status: str         # sent | dry_run | unregistered | failed
    retries: int = 0
    error: str = ""


class FCMClient:
    """Google FCM HTTP v1 sender with cached OAuth2 access token and retry/backoff."""

    def __init__(
        self,
        *,
        enabled: bool,
        project_id: str,
        service_account_file: Path | str,
        retry_delays: tuple[float, ...] = RETRY_DELAYS_SEC,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.enabled = enabled
        self.project_id = project_id
        self.service_account_file = Path(service_account_file)
        self._retry_delays = retry_delays
        self._sa: dict[str, Any] | None = None
        self._access_token: str = ""
        self._token_expires_at: float = 0.0
        self._http = httpx.AsyncClient(timeout=10.0, transport=transport)

    async def close(self) -> None:
        await self._http.aclose()

    def _load_service_account(self) -> dict[str, Any]:
        if self._sa is None:
            if not self.service_account_file.exists():
                raise FileNotFoundError(f"FCM service account JSON not found: {self.service_account_file}")
            self._sa = json.loads(self.service_account_file.read_text(encoding="utf-8"))
        return self._sa

    async def _get_access_token(self) -> str:
        now = time.time()
        if self._access_token and now < self._token_expires_at - 60:
            return self._access_token
        sa = self._load_service_account()
        iat = int(now)
        assertion = jwt.encode(
            {
                "iss": sa["client_email"],
                "scope": FCM_SCOPE,
                "aud": OAUTH_TOKEN_URL,
                "iat": iat,
                "exp": iat + 3600,
            },
            sa["private_key"],
            algorithm="RS256",
        )
        resp = await self._http.post(
            OAUTH_TOKEN_URL,
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": assertion,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        self._access_token = data["access_token"]
        self._token_expires_at = now + float(data.get("expires_in", 3600))
        return self._access_token

    async def send_wake_ring(self, payload: dict[str, Any]) -> SendResult:
        """Send one FCM payload (dry-run when FCM_ENABLED=false)."""
        if not self.enabled:
            log.info("FCM dry-run wake-ring call_id=%s reason=%s", payload["message"]["data"]["call_id"], payload["message"]["data"]["reason"])
            return SendResult(ok=True, status="dry_run", retries=0)
        if not self.project_id:
            return SendResult(ok=False, status="failed", error="FCM_PROJECT_ID missing")

        url = f"https://fcm.googleapis.com/v1/projects/{self.project_id}/messages:send"
        retries = 0
        last_err = ""
        for attempt in range(len(self._retry_delays) + 1):
            try:
                access_token = await self._get_access_token()
                resp = await self._http.post(
                    url,
                    headers={"Authorization": f"Bearer {access_token}"},
                    json=payload,
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}"
                if attempt < len(self._retry_delays):
                    retries += 1
                    await asyncio.sleep(self._retry_delays[attempt])
                    continue
                return SendResult(ok=False, status="failed", retries=retries, error=last_err)

            if resp.status_code == 200:
                return SendResult(ok=True, status="sent", retries=retries)

            err_code = _extract_fcm_error_code(resp)
            if resp.status_code == 404 or err_code in ("UNREGISTERED", "INVALID_ARGUMENT"):
                return SendResult(ok=False, status="unregistered", retries=retries, error=err_code or f"HTTP {resp.status_code}")

            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code} {err_code}".strip()
                if attempt < len(self._retry_delays):
                    retries += 1
                    await asyncio.sleep(self._retry_delays[attempt])
                    continue
                return SendResult(ok=False, status="failed", retries=retries, error=last_err)

            return SendResult(ok=False, status="failed", retries=retries, error=f"HTTP {resp.status_code} {err_code}".strip())

        return SendResult(ok=False, status="failed", retries=retries, error=last_err)
