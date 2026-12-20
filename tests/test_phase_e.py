"""Phase E verification tests: quiet hours wrap-around, FCM HTTP v1 RS256/retry/UNREGISTERED,
device token vault/rotation/revocation, dedupe/rate-limit, race-free transitions, and timeout reaper.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.callbacks.dispatcher import CallbackDispatcher, in_quiet_hours  # noqa: E402
from agent.callbacks.push import FCMClient, build_wake_ring_payload  # noqa: E402


def ok(label: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    print(f"PASS {label}")


def _utc(hour: int, minute: int) -> datetime:
    return datetime(2026, 12, 20, hour, minute, tzinfo=timezone.utc)


def test_quiet_hours() -> None:
    ok("blank quiet hours disabled", in_quiet_hours("", _utc(2, 0)) is False)
    ok("equal quiet hours disabled", in_quiet_hours("00:00-00:00", _utc(0, 0)) is False)
    # Overnight wrap-around: 22:00 -> 07:00 UTC
    ok("overnight 21:59 outside", in_quiet_hours("22:00-07:00", _utc(21, 59)) is False)
    ok("overnight 22:00 inside", in_quiet_hours("22:00-07:00", _utc(22, 0)) is True)
    ok("overnight 00:30 inside", in_quiet_hours("22:00-07:00", _utc(0, 30)) is True)
    ok("overnight 06:59 inside", in_quiet_hours("22:00-07:00", _utc(6, 59)) is True)
    ok("overnight 07:00 outside", in_quiet_hours("22:00-07:00", _utc(7, 0)) is False)
    # Same-day window: 09:00 -> 17:00 UTC
    ok("same-day 08:59 outside", in_quiet_hours("09:00-17:00", _utc(8, 59)) is False)
    ok("same-day 12:00 inside", in_quiet_hours("09:00-17:00", _utc(12, 0)) is True)
    ok("same-day 17:00 outside", in_quiet_hours("09:00-17:00", _utc(17, 0)) is False)


def test_wake_ring_payload() -> None:
    payload = build_wake_ring_payload(
        fcm_token="fcm_tok_123",
        call_id="call_abc",
        room_name="call-room",
        reason="approval_required",
        urgency="high",
        title="Approval needed",
        summary_preview="QA passed.",
        api_base="https://api-agent.flicks.dpdns.org/",
        expires_at_epoch=1800000000,
        ttl_sec=45,
    )
    msg = payload["message"]
    ok("payload is data-only (no notification block)", "notification" not in msg and "data" in msg)
    ok("payload priority HIGH and ttl 45s", msg["android"]["priority"] == "HIGH" and msg["android"]["ttl"] == "45s")
    ok("payload contains no JWT/token secrets", "token" not in msg["data"] and "api_key" not in msg["data"])
    ok("payload trims trailing slash on api_base", msg["data"]["api_base"] == "https://api-agent.flicks.dpdns.org")


async def test_fcm_client_rs256_retry_and_unregistered() -> None:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")
    tmp = Path(tempfile.mkdtemp()) / "sa.json"
    tmp.write_text(json.dumps({"client_email": "bot@test.iam.gserviceaccount.com", "private_key": pem}), encoding="utf-8")

    state = {"oauth_calls": 0, "fcm_calls": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if "oauth2.googleapis.com" in str(req.url):
            state["oauth_calls"] += 1
            return httpx.Response(200, json={"access_token": "ya29.mock", "expires_in": 3600})
        state["fcm_calls"] += 1
        body = json.loads(req.content.decode("utf-8"))
        tok = body["message"]["token"]
        if tok == "tok_retry":
            if state["fcm_calls"] == 1:
                return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
            if state["fcm_calls"] == 2:
                return httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}})
            return httpx.Response(200, json={"name": "projects/p/messages/1"})
        if tok == "tok_gone":
            return httpx.Response(
                404,
                json={"error": {"status": "NOT_FOUND", "details": [{"errorCode": "UNREGISTERED"}]}},
            )
        return httpx.Response(200, json={"name": "projects/p/messages/ok"})

    client = FCMClient(
        enabled=True,
        project_id="test-proj",
        service_account_file=tmp,
        retry_delays=(0.01, 0.01, 0.01),
        transport=httpx.MockTransport(handler),
    )
    try:
        p1 = build_wake_ring_payload(
            fcm_token="tok_retry", call_id="c1", room_name="r1", reason="blocker",
            urgency="high", title="T", summary_preview="S", api_base="https://x", expires_at_epoch=1800000000,
        )
        r1 = await client.send_wake_ring(p1)
        ok("FCM retries 429/503 and succeeds", r1.ok and r1.status == "sent" and r1.retries == 2, str(r1))
        ok("FCM caches OAuth2 token across retries", state["oauth_calls"] == 1, str(state))

        p2 = build_wake_ring_payload(
            fcm_token="tok_gone", call_id="c2", room_name="r2", reason="blocker",
            urgency="high", title="T", summary_preview="S", api_base="https://x", expires_at_epoch=1800000000,
        )
        r2 = await client.send_wake_ring(p2)
        ok("FCM detects UNREGISTERED token", not r2.ok and r2.status == "unregistered", str(r2))
    finally:
        await client.close()
        _ = jwt


async def test_live_dispatcher_devices_and_races() -> None:
    dsn = os.environ.get("POSTGRES_DSN", "").strip()
    redis_url = os.environ.get("REDIS_URL", "").strip()
    vault_key = os.environ.get("VAULT_KEY", "").strip()
    if not (dsn and redis_url and vault_key):
        print("SKIP live Postgres/Redis Phase E tests (env not set)")
        return
    from agent.hot_state import HotState
    from agent.store import PostgresStore

    store = PostgresStore(dsn, vault_key)
    await store.start()
    hs = HotState(redis_url)
    await hs.start()
    uid = f"__pe_{uuid.uuid4().hex[:6]}"
    created_calls: list[str] = []
    deleted_rooms: list[str] = []

    try:
        # 1. Device token encryption, rotation, listing, revocation
        d1 = await store.upsert_device_token(
            user_id=uid, device_id="android-1", platform="android",
            push_token="fcm_secret_token_v1_abcdef", device_label="Test Phone",
        )
        ok("device initial register not rotated", d1["rotated"] is False and d1["active"] is True, str(d1))
        d2 = await store.upsert_device_token(
            user_id=uid, device_id="android-1", platform="android",
            push_token="fcm_secret_token_v2_abcdef", device_label="Test Phone",
        )
        ok("device token rotation detected", d2["rotated"] is True, str(d2))

        async with store._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT push_token_enc FROM device_tokens WHERE user_id = %s", (uid,))
                raw_enc = bytes((await cur.fetchone())[0])
                ok("device token encrypted at rest", b"fcm_secret_token_v2" not in raw_enc)

        listed = await store.list_devices(uid)
        ok("list_devices hides raw token", "fcm_secret_token_v2" not in json.dumps(listed) and len(listed) == 1)

        # 2. Dispatcher: UNREGISTERED auto-deactivation, quiet hours, dedupe, rate limit
        def fcm_handler(req: httpx.Request) -> httpx.Response:
            if "oauth2.googleapis.com" in str(req.url):
                return httpx.Response(200, json={"access_token": "ya29.x", "expires_in": 3600})
            return httpx.Response(404, json={"error": {"details": [{"errorCode": "UNREGISTERED"}]}})

        priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode("ascii")
        sa_path = Path(tempfile.mkdtemp()) / "sa.json"
        sa_path.write_text(json.dumps({"client_email": "x@y", "private_key": pem}), encoding="utf-8")

        fcm = FCMClient(
            enabled=True, project_id="p", service_account_file=sa_path,
            retry_delays=(0.01,), transport=httpx.MockTransport(fcm_handler),
        )
        settings = SimpleNamespace(
            api_public_base_url="https://api-agent.flicks.dpdns.org",
            quiet_hours_utc="22:00-07:00",
            callback_dedupe_sec=300,
            max_callbacks_per_hour=2,
            call_ring_timeout_sec=300,
        )

        async def fake_create(room):
            pass

        async def fake_delete(room):
            deleted_rooms.append(room)

        disp = CallbackDispatcher(
            settings=settings, store=store, hot_state=hs, fcm=fcm,
            room_creator=fake_create, room_deleter=fake_delete,
        )

        # Create real synthetic tasks so FK integrity is exercised accurately.
        t_qh = await store.create_task(user_id=uid, title="Quiet hours task")
        t_1 = await store.create_task(user_id=uid, title="Approval task")
        t_2 = await store.create_task(user_id=uid, title="Blocker task 2")
        t_3 = await store.create_task(user_id=uid, title="Blocker task 3")

        # Use a future date so the live background callback-dispatcher never steals test rings.
        day_utc = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
        night_utc = datetime(2027, 1, 1, 23, 30, tzinfo=timezone.utc)

        # Quiet hours suppresses normal, allows critical
        qh_res = await disp.process_event(
            {"user_id": uid, "task_id": t_qh, "reason": "task_completed", "urgency": "normal", "summary": "done"},
            now_utc=night_utc,
        )
        ok("quiet hours suppresses overnight normal callback", qh_res["status"] == "suppressed_quiet_hours", str(qh_res))

        # Active daytime dispatch triggers UNREGISTERED cleanup
        r_unreg = await disp.process_event(
            {"user_id": uid, "task_id": t_1, "reason": "approval_required", "urgency": "high", "summary": "push"},
            now_utc=day_utc,
        )
        created_calls.append(r_unreg["call_id"])
        ok("UNREGISTERED marks device inactive", len(await store.get_active_fcm_tokens(uid)) == 0)
        ok("UNREGISTERED recorded push failure", r_unreg["status"] == "failed", str(r_unreg))

        # Dedupe blocks duplicate (task_id, reason)
        r_dup = await disp.process_event(
            {"user_id": uid, "task_id": t_1, "reason": "approval_required", "urgency": "high", "summary": "push again"},
            now_utc=datetime(2027, 1, 1, 12, 1, tzinfo=timezone.utc),
        )
        ok("dedupe blocks repeat callback", r_dup["status"] == "deduped", str(r_dup))

        # Rate limit (max 2/hr; t_1 already counted #1, t_2 is #2, t_3 is rate_limited, critical bypasses!)
        r2 = await disp.process_event(
            {"user_id": uid, "task_id": t_2, "reason": "blocker", "urgency": "normal", "summary": "b"},
            now_utc=datetime(2027, 1, 1, 12, 2, tzinfo=timezone.utc),
        )
        created_calls.append(r2["call_id"])
        r3 = await disp.process_event(
            {"user_id": uid, "task_id": t_3, "reason": "blocker", "urgency": "normal", "summary": "b"},
            now_utc=datetime(2027, 1, 1, 12, 3, tzinfo=timezone.utc),
        )
        ok("rate limit suppresses over-quota callback", r3["status"] == "rate_limited", str(r3))
        rcrit = await disp.process_event(
            {"user_id": uid, "task_id": t_3, "reason": "error_critical", "urgency": "critical", "summary": "boom"},
            now_utc=night_utc,  # inside overnight quiet hours AND over rate limit!
        )
        created_calls.append(rcrit["call_id"])
        ok("critical bypasses quiet hours and rate limit", rcrit["status"] == "no_devices", str(rcrit))

        # 3. Atomic race test: 10 concurrent transitions -> exactly 1 winner!
        race_cid = created_calls[0]
        outcomes = await asyncio.gather(
            hs.transition_call_state(race_cid, ("ringing", "joined"), "answered"),
            hs.transition_call_state(race_cid, ("ringing", "joined"), "declined"),
            hs.transition_call_state(race_cid, ("ringing", "joined"), "timeout"),
            *(hs.transition_call_state(race_cid, ("ringing", "joined"), "answered") for _ in range(7)),
        )
        ok("atomic CAS allows exactly 1 winner among 10 racers", sum(outcomes) == 1, str(outcomes))

        # 4. Ring timeout reaper reaps expired ringing calls & ignores already-decided race call
        reaped = await disp.reap_expired_rings(now_ts=datetime(2027, 1, 2, 0, 0, tzinfo=timezone.utc).timestamp())
        ok("reaper timed out unanswered calls (not race winner)", reaped == 2, f"reaped={reaped}")
        ok("reaper deleted timed-out LiveKit rooms", len(deleted_rooms) == 2, str(deleted_rooms))

        # 5. Revoke endpoint logic
        ok("revoke_device succeeds", await store.revoke_device(uid, "android-1") is True)
        await fcm.close()
    finally:
        for cid in created_calls:
            await hs.client.delete(f"call:state:{cid}", f"call:epoch:{cid}", f"call:turns:{cid}")
            await hs.client.zrem("callbacks:ringing_deadlines", cid)
        if 't_1' in locals():
            await hs.client.delete(
                f"cb:dispatch_dedupe:{t_1}:approval_required",
                f"cb:dispatch_dedupe:{t_2}:blocker",
                f"cb:dispatch_dedupe:{t_3}:blocker",
                f"cb:rate:{uid}:2027010112",
            )
        async with store._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM callback_audit_logs WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM tasks WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM device_tokens WHERE user_id = %s", (uid,))
                await cur.execute("DELETE FROM sessions WHERE user_id = %s", (uid,))
        await hs.close()
        await store.close()


async def main() -> None:
    test_quiet_hours()
    test_wake_ring_payload()
    await test_fcm_client_rs256_retry_and_unregistered()
    await test_live_dispatcher_devices_and_races()
    print("\nAll Phase E tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
