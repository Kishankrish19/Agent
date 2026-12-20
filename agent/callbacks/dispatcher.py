"""Autonomous Callback Dispatcher (agent-callback-dispatcher.service).

Consumes Redis stream `callbacks:outbound`, enforces dedupe/cooldown, hourly rate limit,
and overnight-safe QUIET_HOURS_UTC, pre-warms LiveKit + voice worker with greeting_text,
dispatches high-priority data-only Android FCM wake-rings, and reaps timed-out rings
atomically so /answer, /decline, and timeout can never race.
"""
from __future__ import annotations

import asyncio
import logging
import signal
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from ..config import load_settings
from ..hot_state import HotState
from ..observability import init_observability, shutdown_observability, start_span
from ..store import PostgresStore
from ..voice.protocol import CALL_JOIN_STREAM_KEY
from .push import FCMClient, build_wake_ring_payload

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("agent.callbacks.dispatcher")

DISPATCHER_HEARTBEAT_KEY = "presence:callback_dispatcher"
DISPATCHER_HEARTBEAT_TTL_SEC = 30
RINGING_ZSET_KEY = "callbacks:ringing_deadlines"


def _parse_hhmm(value: str) -> int:
    hh, mm = value.strip().split(":")
    h, m = int(hh), int(mm)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid HH:MM time: {value}")
    return h * 60 + m


def in_quiet_hours(spec: str, now_utc: datetime | None = None) -> bool:
    """Return True if now_utc falls inside HH:MM-HH:MM UTC (supports overnight wrap-around)."""
    raw = (spec or "").strip()
    if not raw or "-" not in raw:
        return False
    start_s, end_s = raw.split("-", 1)
    start = _parse_hhmm(start_s)
    end = _parse_hhmm(end_s)
    if start == end:
        return False
    now = now_utc or datetime.now(timezone.utc)
    cur = now.hour * 60 + now.minute
    if start < end:
        return start <= cur < end
    # Overnight wrap-around (e.g. 22:00-07:00)
    return cur >= start or cur < end


def _short_summary(summary: str, max_len: int = 160) -> str:
    clean = " ".join((summary or "").strip().split())
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or clean[:max_len]) + "..."


def _build_greeting(reason: str, summary: str) -> str:
    clean = _short_summary(summary, 160)
    if reason == "approval_required":
        return f"Boss, I need your approval. {clean}" if clean else "Boss, I need your approval before continuing."
    if reason == "blocker":
        return f"Boss, a task is blocked. {clean}" if clean else "Boss, a task is blocked and needs your input."
    if reason == "error_critical":
        return f"Boss, urgent task error. {clean}" if clean else "Boss, an engineering task hit a critical error."
    return f"Boss, quick update. {clean}" if clean else "Boss, your task has finished."


def _title_for(reason: str) -> str:
    return {
        "approval_required": "Approval needed",
        "blocker": "Task blocked",
        "error_critical": "Critical agent error",
        "task_completed": "Task completed",
    }.get(reason, "Agent update")


async def _delete_livekit_room(settings: Any, room_name: str) -> None:
    if not settings.livekit_api_key or not settings.livekit_api_secret or not room_name:
        return
    from livekit.api import DeleteRoomRequest, LiveKitAPI

    lk = LiveKitAPI(settings.livekit_url, settings.livekit_api_key, settings.livekit_api_secret)
    try:
        await lk.room.delete_room(DeleteRoomRequest(room=room_name))
    except Exception as exc:
        log.debug("delete_room ignored (%s): %s", room_name, type(exc).__name__)
    finally:
        await lk.aclose()


async def _create_livekit_room(settings: Any, room_name: str) -> None:
    if not settings.livekit_api_key or not settings.livekit_api_secret:
        return
    from livekit.api import CreateRoomRequest, LiveKitAPI

    lk = LiveKitAPI(settings.livekit_url, settings.livekit_api_key, settings.livekit_api_secret)
    try:
        await lk.room.create_room(CreateRoomRequest(name=room_name, empty_timeout=120, max_participants=4))
    except Exception as exc:
        log.warning("LiveKit room pre-create warning: %s", type(exc).__name__)
    finally:
        await lk.aclose()


class CallbackDispatcher:
    def __init__(
        self,
        *,
        settings: Any,
        store: PostgresStore,
        hot_state: HotState,
        fcm: FCMClient,
        room_creator=None,
        room_deleter=None,
    ):
        self.settings = settings
        self.store = store
        self.hot_state = hot_state
        self.fcm = fcm
        self._create_room = room_creator or (lambda room: _create_livekit_room(settings, room))
        self._delete_room = room_deleter or (lambda room: _delete_livekit_room(settings, room))

    async def process_event(self, fields: dict[str, str], *, now_utc: datetime | None = None) -> dict[str, Any]:
        """Process one outbound callback event with dedupe, rate limit, quiet hours, and FCM."""
        user_id = fields.get("user_id") or "me"
        task_id = fields.get("task_id") or None
        reason = fields.get("reason") or "task_completed"
        urgency = (fields.get("urgency") or "normal").lower()
        summary = (fields.get("summary") or "")[:280]
        approval_id = fields.get("approval_id") or None
        now_dt = now_utc or datetime.now(timezone.utc)
        now_ts = int(now_dt.timestamp())

        with start_span("callback.dispatch", {"user.id": user_id, "callback.reason": reason, "callback.urgency": urgency}):
            # 1. Quiet hours (critical always overrides)
            if urgency != "critical" and in_quiet_hours(self.settings.quiet_hours_utc, now_dt):
                call_id = f"cbq_{uuid.uuid4().hex[:14]}"
                await self.store.log_callback_full(
                    call_id=call_id,
                    user_id=user_id,
                    task_id=task_id,
                    direction="outbound",
                    reason=reason,
                    urgency=urgency,
                    room_name="",
                    push_channel="none",
                    push_status="suppressed_quiet_hours",
                    summary_preview=summary,
                    outcome="suppressed_quiet_hours",
                )
                return {"status": "suppressed_quiet_hours", "call_id": call_id}

            # 2. Dedupe / cooldown (skip if already set by supervisor or prior event; critical bypasses)
            dedupe_key = f"cb:dispatch_dedupe:{task_id or user_id}:{reason}"
            if urgency != "critical":
                ok = await self.hot_state.client.set(
                    dedupe_key, "1", nx=True, ex=int(self.settings.callback_dedupe_sec)
                )
                if not ok:
                    return {"status": "deduped"}

            # 3. Hourly rate limit (critical bypasses)
            rate_key = f"cb:rate:{user_id}:{now_dt.strftime('%Y%m%d%H')}"
            if urgency != "critical":
                cnt = int(await self.hot_state.client.incr(rate_key))
                if cnt == 1:
                    await self.hot_state.client.expire(rate_key, 3700)
                if cnt > int(self.settings.max_callbacks_per_hour):
                    call_id = f"cbr_{uuid.uuid4().hex[:14]}"
                    await self.store.log_callback_full(
                        call_id=call_id,
                        user_id=user_id,
                        task_id=task_id,
                        direction="outbound",
                        reason=reason,
                        urgency=urgency,
                        room_name="",
                        push_channel="none",
                        push_status="rate_limited",
                        summary_preview=summary,
                        outcome="rate_limited",
                    )
                    return {"status": "rate_limited", "call_id": call_id}

            # 4. Create room + ring record + pre-warm voice worker with greeting_text
            call_id = f"call_{uuid.uuid4().hex[:16]}"
            room_name = f"call-{uuid.uuid4().hex[:12]}"
            session_id = f"call_{call_id}"
            ttl_sec = int(self.settings.call_ring_timeout_sec)
            expires_dt = now_dt + timedelta(seconds=ttl_sec)
            expires_epoch = int(expires_dt.timestamp())
            greeting = _build_greeting(reason, summary)
            title = f"{_title_for(reason)}: {approval_id}" if approval_id else _title_for(reason)

            if await self.store.load_session(user_id, session_id) is None:
                await self.store.save_session(user_id, session_id, self.store.empty_state())

            await self.store.log_callback_full(
                call_id=call_id,
                user_id=user_id,
                task_id=task_id,
                direction="outbound",
                reason=reason,
                urgency=urgency,
                room_name=room_name,
                push_channel="fcm",
                push_status="pending",
                summary_preview=summary,
                greeting_text=greeting,
                ring_started_at=now_dt,
                expires_at=expires_dt,
                outcome="initiated",
            )
            await self.hot_state.set_call_state(
                call_id,
                {
                    "room": room_name,
                    "user_id": user_id,
                    "session_id": session_id,
                    "state": "ringing",
                    "reason": reason,
                    "urgency": urgency,
                    "summary": summary,
                    "preview_url": fields.get("preview_url", ""),
                    "expires_at": expires_epoch,
                    "turn_epoch": 0,
                },
                ttl=max(3600, ttl_sec + 300),
            )
            await self.hot_state.client.zadd(RINGING_ZSET_KEY, {call_id: expires_epoch})

            await self._create_room(room_name)
            await self.hot_state.client.xadd(
                CALL_JOIN_STREAM_KEY,
                {
                    "call_id": call_id,
                    "room_name": room_name,
                    "user_id": user_id,
                    "session_id": session_id,
                    "greeting_text": greeting,
                    "reason": reason,
                    "task_id": task_id or "",
                    "summary": summary[:280],
                },
                maxlen=500,
                approximate=True,
            )

            # 5. Send high-priority data-only FCM wake-ring to all active Android devices
            devices = await self.store.get_active_fcm_tokens(user_id)
            if not devices:
                push_status = "no_devices_dry_run" if not self.fcm.enabled else "no_devices"
                await self.store.mark_callback_push(call_id, push_status=push_status, retry_count=0)
                return {"status": push_status, "call_id": call_id, "room": room_name}

            sent_ok = 0
            total_retries = 0
            last_err = ""
            for dev in devices:
                payload = build_wake_ring_payload(
                    fcm_token=dev["token"],
                    call_id=call_id,
                    room_name=room_name,
                    reason=reason,
                    urgency=urgency,
                    title=title,
                    summary_preview=summary,
                    api_base=self.settings.api_public_base_url,
                    expires_at_epoch=expires_epoch,
                    ttl_sec=ttl_sec,
                )
                res = await self.fcm.send_wake_ring(payload)
                total_retries += res.retries
                if res.ok:
                    sent_ok += 1
                elif res.status == "unregistered":
                    await self.store.deactivate_token_by_hash(dev["token_sha256"])
                    last_err = res.error
                else:
                    last_err = res.error

            if sent_ok > 0:
                push_status = "dry_run" if not self.fcm.enabled else "sent"
            else:
                push_status = "failed"
            await self.store.mark_callback_push(
                call_id, push_status=push_status, retry_count=total_retries, error_detail=last_err or None
            )
            log.info("Dispatched callback call_id=%s reason=%s push=%s sent=%d/%d", call_id, reason, push_status, sent_ok, len(devices))
            return {"status": push_status, "call_id": call_id, "room": room_name, "sent": sent_ok}

    async def reap_expired_rings(self, *, now_ts: float | None = None) -> int:
        """Atomically transition unanswered expired ringing calls to timeout & delete rooms."""
        cutoff = now_ts if now_ts is not None else time.time()
        expired_ids = await self.hot_state.client.zrangebyscore(RINGING_ZSET_KEY, "-inf", cutoff)
        reaped = 0
        for call_id in expired_ids:
            # Always pop from ZSET first so finished calls don't linger; atomic transition guards races.
            await self.hot_state.client.zrem(RINGING_ZSET_KEY, call_id)
            won = await self.hot_state.transition_call_state(call_id, ("ringing", "joined"), "timeout")
            if not won:
                continue
            pg_won = await self.store.mark_callback_timeout(call_id)
            if not pg_won:
                continue
            state = await self.hot_state.get_call_state(call_id)
            room_name = state.get("room", "")
            if room_name:
                await self._delete_room(room_name)
            reaped += 1
            log.info("Reaped timed-out callback call_id=%s room=%s", call_id, room_name)
        return reaped


async def run_dispatcher() -> None:
    settings = load_settings()
    if settings.storage_backend != "postgres" or not settings.redis_url:
        raise SystemExit("agent-callback-dispatcher requires STORAGE_BACKEND=postgres and REDIS_URL")

    init_observability(settings, service_name="agent-callback-dispatcher")
    store = PostgresStore(settings.postgres_dsn, settings.vault_key, min_size=1, max_size=4)
    await store.start()
    hot_state = HotState(settings.redis_url)
    await hot_state.start()
    fcm = FCMClient(
        enabled=settings.fcm_enabled,
        project_id=settings.fcm_project_id,
        service_account_file=settings.fcm_service_account_file,
    )
    dispatcher = CallbackDispatcher(settings=settings, store=store, hot_state=hot_state, fcm=fcm)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    log.info("agent-callback-dispatcher ready (fcm_enabled=%s, ring_timeout=%ds)", settings.fcm_enabled, settings.call_ring_timeout_sec)
    try:
        while not stop_event.is_set():
            try:
                await hot_state.client.set(DISPATCHER_HEARTBEAT_KEY, str(int(time.time())), ex=DISPATCHER_HEARTBEAT_TTL_SEC)
                await dispatcher.reap_expired_rings()
            except Exception as exc:
                log.warning("Dispatcher tick warning: %s", type(exc).__name__)

            try:
                entries = await hot_state.read_callbacks(consumer="disp-1", count=4, block_ms=1000)
            except Exception as exc:
                log.warning("callbacks:outbound read error: %s", type(exc).__name__)
                await asyncio.sleep(1)
                continue

            for _stream, messages in entries or []:
                for entry_id, fields in messages:
                    try:
                        await dispatcher.process_event(fields)
                    except Exception:
                        log.exception("Failed to process callback entry %s", entry_id)
                    finally:
                        await hot_state.ack_callback(entry_id)
    finally:
        log.info("agent-callback-dispatcher shutting down")
        await fcm.close()
        await hot_state.close()
        await store.close()
        shutdown_observability()


if __name__ == "__main__":
    asyncio.run(run_dispatcher())
