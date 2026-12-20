"""LiveKit Voice Worker (agent-voice-worker.service).

Joins LiveKit rooms dispatched via Redis stream `calls:join`, publishes 48 kHz mono Opus
from single-thread Piper ARM64 TTS, routes DataChannel v1 (`voice.ctrl` / `voice.stream`),
and enforces instant Redis Lua `turn_epoch` barge-in cancellation.
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal
import time
from datetime import timedelta
from typing import Any

from redis.exceptions import ResponseError

from ..config import load_settings
from ..hot_state import HotState
from ..llm import LLM, LLMError
from ..memory import MemoryInjector
from ..observability import current_trace_id, init_observability, shutdown_observability, start_span
from ..store import PostgresStore
from .chunker import SentenceChunker, estimate_spoken_chars
from .protocol import (
    CALL_JOIN_GROUP,
    CALL_JOIN_STREAM_KEY,
    TOPIC_CTRL,
    TOPIC_STREAM,
    VOICE_HEARTBEAT_KEY,
    VOICE_HEARTBEAT_TTL_SEC,
    ApprovalDecisionIn,
    BargeInIn,
    CallAcceptedIn,
    CallHangupIn,
    SttFinalIn,
    SttPartialIn,
    TaskCommandIn,
    encode_server_event,
    parse_client_message,
)
from .tts_piper import FRAME_MS, FRAME_SAMPLES, TARGET_SAMPLE_RATE, PiperTTS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("agent.voice.worker")

VOICE_SYSTEM_PROMPT = (
    "You are the concise English-only voice assistant for an autonomous AI software company. "
    "Answer in 1 to 3 short, natural spoken sentences with no markdown, code blocks, or bullet lists. "
    "Be direct and honest about current task status."
)


def _mint_agent_token(api_key: str, api_secret: str, room_name: str, identity: str = "agent-voice") -> str:
    from livekit.api import AccessToken, VideoGrants

    return (
        AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name("AI Software Company")
        .with_ttl(timedelta(hours=2))
        .with_grants(
            VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .to_jwt()
    )


class CallSession:
    """Manages one active LiveKit call room with instant barge-in cancellation."""

    def __init__(
        self,
        *,
        call_id: str,
        room_name: str,
        user_id: str,
        session_id: str,
        settings: Any,
        store: PostgresStore,
        hot_state: HotState,
        llm: LLM,
        memory: MemoryInjector,
        tts: PiperTTS,
        greeting_text: str = "",
    ):
        self.call_id = call_id
        self.room_name = room_name
        self.user_id = user_id
        self.session_id = session_id
        self.settings = settings
        self.store = store
        self.hot_state = hot_state
        self.llm = llm
        self.memory = memory
        self.tts = tts
        self._greeting_text = (greeting_text or "").strip()
        self._greeting_frames = None
        self._greeting_stats = None
        self._greeting_played = False

        self._room = None
        self._audio_source = None
        self._turn_task: asyncio.Task | None = None
        self._active_epoch: int = 0
        self._active_chunk_id: int = 0
        self._active_intended_text: str = ""
        self._active_spoken_started_at: float = 0.0
        self._active_total_audio_ms: float = 0.0
        self._done = asyncio.Event()
        self._started_at = time.monotonic()

    async def _send_ctrl(self, event_type: str, **fields: Any) -> None:
        if self._room is None:
            return
        data = encode_server_event(event_type, self.call_id, **fields)
        try:
            await self._room.local_participant.publish_data(data, reliable=True, topic=TOPIC_CTRL)
        except Exception as exc:
            log.debug("DataChannel send failed (%s): %s", event_type, type(exc).__name__)

    async def _clear_audio_queue(self) -> None:
        if self._audio_source is not None and hasattr(self._audio_source, "clear_queue"):
            try:
                self._audio_source.clear_queue()
            except Exception as exc:
                log.debug("clear_queue failed: %s", type(exc).__name__)

    async def handle_barge_in(self, utterance_id: str = "") -> int:
        """Atomically bump Redis epoch, cancel active LLM+TTS turn, and flush audio queue."""
        t0 = time.monotonic()
        with start_span("barge_in.abort", {"call.id": self.call_id, "utterance.id": utterance_id}) as span:
            new_epoch = await self.hot_state.bump_epoch_and_mark_barge_in(self.call_id, utterance_id)
            stopped_chunk = self._active_chunk_id
            intended = self._active_intended_text
            elapsed_ms = (
                (time.monotonic() - self._active_spoken_started_at) * 1000.0
                if self._active_spoken_started_at > 0
                else 0.0
            )
            spoken_chars = estimate_spoken_chars(intended, elapsed_ms, self._active_total_audio_ms)

            if self._turn_task and not self._turn_task.done():
                self._turn_task.cancel()
                try:
                    await self._turn_task
                except (asyncio.CancelledError, Exception):
                    pass
            await self._clear_audio_queue()
            self._active_epoch = new_epoch
            self._active_spoken_started_at = 0.0

            abort_ms = round((time.monotonic() - t0) * 1000.0, 2)
            span.set_attribute("barge_in.new_epoch", new_epoch)
            span.set_attribute("barge_in.abort_ms", abort_ms)
            span.set_attribute("barge_in.spoken_chars_est", spoken_chars)

            await self._send_ctrl(
                "tts.interrupted",
                turn_epoch=new_epoch,
                stopped_chunk_id=stopped_chunk,
                spoken_chars_est=spoken_chars,
            )
            if intended:
                heard = intended[:spoken_chars].rstrip()
                await self.hot_state.append_turn(
                    self.call_id,
                    {
                        "role": "assistant",
                        "turn_epoch": new_epoch - 1,
                        "intended_text": intended,
                        "spoken_chars_est": spoken_chars,
                        "barge_in_truncated": True,
                    },
                )
                try:
                    await self.store.append_message(
                        session_id=self.session_id,
                        user_id=self.user_id,
                        call_id=self.call_id,
                        turn_epoch=new_epoch - 1,
                        role="assistant",
                        speaker="voice_concierge",
                        content=heard or "(interrupted before speech)",
                        intended_text=intended,
                        barge_in_truncated=True,
                        trace_id=current_trace_id(),
                    )
                except Exception as exc:
                    log.warning("Failed to persist barge-in truncated message: %s", type(exc).__name__)
            return new_epoch

    async def _speak_turn(self, epoch: int, text: str) -> None:
        from livekit import rtc

        trace_id = None
        full_parts: list[str] = []
        chunker = SentenceChunker()
        chunk_id = 0
        self._active_epoch = epoch
        self._active_chunk_id = 0
        self._active_intended_text = ""
        self._active_spoken_started_at = 0.0
        self._active_total_audio_ms = 0.0

        with start_span("voice.turn", {"call.id": self.call_id, "turn.epoch": epoch}) as root_span:
            trace_id = current_trace_id()
            await self._send_ctrl(
                "agent.state",
                turn_epoch=epoch,
                state="thinking",
                model_tier="fast",
                trace_id=trace_id,
            )
            await self.hot_state.append_turn(self.call_id, {"role": "user", "turn_epoch": epoch, "text": text})
            try:
                await self.store.append_message(
                    session_id=self.session_id,
                    user_id=self.user_id,
                    call_id=self.call_id,
                    turn_epoch=epoch,
                    role="user",
                    speaker="mobile_owner",
                    content=text,
                    trace_id=trace_id,
                )
            except Exception as exc:
                log.warning("Failed to persist user voice transcript: %s", type(exc).__name__)

            sess = await self.store.load_session(self.user_id, self.session_id) or self.store.empty_state()
            msgs = list(sess.get("messages") or [])
            msgs.append({"role": "user", "content": text})
            assembled = await self.memory.build(
                self.store,
                user_id=self.user_id,
                session_id=self.session_id,
                project_key="global",
                query=text,
                mode="voice",
                messages=msgs,
            )
            sys_content = VOICE_SYSTEM_PROMPT
            if assembled.context_text:
                sys_content += "\n\nShared context:\n" + assembled.context_text

            first_audio_emitted = False
            loop = asyncio.get_running_loop()

            async def _play_chunk(sentence: str) -> None:
                nonlocal chunk_id, first_audio_emitted
                if await self.hot_state.get_turn_epoch(self.call_id) != epoch:
                    raise asyncio.CancelledError()
                chunk_id += 1
                self._active_chunk_id = chunk_id
                self._active_intended_text = " ".join([*full_parts, sentence]).strip()
                with start_span("tts.synthesize", {"call.id": self.call_id, "chunk.id": chunk_id}) as tts_span:
                    frames, stats = await loop.run_in_executor(None, self.tts.synthesize_frames, sentence)
                    tts_span.set_attribute("tts.audio_ms", stats.audio_ms)
                    tts_span.set_attribute("tts.synth_ms", stats.synth_ms)
                    tts_span.set_attribute("tts.rtf", stats.rtf)
                if await self.hot_state.get_turn_epoch(self.call_id) != epoch:
                    raise asyncio.CancelledError()
                self._active_total_audio_ms += stats.audio_ms
                if not first_audio_emitted:
                    self._active_spoken_started_at = time.monotonic()
                    first_audio_emitted = True
                    await self._send_ctrl(
                        "agent.state",
                        turn_epoch=epoch,
                        state="speaking",
                        model_tier="fast",
                        trace_id=trace_id,
                    )
                    with start_span("webrtc.audio_first_frame", {"call.id": self.call_id, "turn.epoch": epoch}):
                        pass
                await self._send_ctrl("tts.start", turn_epoch=epoch, chunk_id=chunk_id, text=sentence)
                for pcm_frame in frames:
                    if await self.hot_state.get_turn_epoch(self.call_id) != epoch:
                        await self._clear_audio_queue()
                        raise asyncio.CancelledError()
                    if self._audio_source is not None:
                        lf = rtc.AudioFrame(
                            data=pcm_frame.tobytes(),
                            sample_rate=TARGET_SAMPLE_RATE,
                            num_channels=1,
                            samples_per_channel=FRAME_SAMPLES,
                        )
                        await self._audio_source.capture_frame(lf)
                    await asyncio.sleep(FRAME_MS / 1000.0 * 0.5)
                full_parts.append(sentence)

            llm_failed = False
            try:
                async for ev in self.llm.stream_chat(
                    [{"role": "system", "content": sys_content}, *assembled.history],
                    tools=[],
                    session_id=self.session_id,
                    role="voice_concierge",
                    max_tokens=220,
                ):
                    if ev["type"] == "delta":
                        for sentence in chunker.push(ev["text"]):
                            await _play_chunk(sentence)
                    elif ev["type"] == "done":
                        res = ev["result"]
                        root_span.set_attribute("llm.routed_via", res.routed_via or res.model_requested)

                for sentence in chunker.flush():
                    await _play_chunk(sentence)
            except asyncio.CancelledError:
                raise
            except (LLMError, Exception) as exc:
                llm_failed = True
                log.warning("Voice turn failed call_id=%s epoch=%d: %s", self.call_id, epoch, exc)
                await self._send_ctrl("error", code="llm_error", message=str(exc)[:200])
                if not full_parts:
                    try:
                        await _play_chunk("Sorry, the AI providers are slow right now. Please try again.")
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass

            full_text = " ".join(full_parts).strip()
            await self._send_ctrl("tts.end", turn_epoch=epoch)
            await self._send_ctrl("agent.state", turn_epoch=epoch, state="listening", model_tier="fast", trace_id=trace_id)
            if full_text and not llm_failed:
                sess["messages"] = [*msgs, {"role": "assistant", "content": full_text}]
                await self.store.save_session(self.user_id, self.session_id, sess)
                await self.hot_state.append_turn(self.call_id, {"role": "assistant", "turn_epoch": epoch, "text": full_text})
                try:
                    await self.store.append_message(
                        session_id=self.session_id,
                        user_id=self.user_id,
                        call_id=self.call_id,
                        turn_epoch=epoch,
                        role="assistant",
                        speaker="voice_concierge",
                        content=full_text,
                        trace_id=trace_id,
                    )
                except Exception as exc:
                    log.warning("Failed to persist assistant voice transcript: %s", type(exc).__name__)
            self._active_intended_text = ""

    async def handle_data(self, topic: str, payload: bytes) -> None:
        with start_span("webrtc.dc_receive", {"call.id": self.call_id, "dc.topic": topic}):
            try:
                msg = parse_client_message(payload)
            except Exception as exc:
                log.warning("Invalid DataChannel payload on %s: %s", topic, exc)
                await self._send_ctrl("error", code="invalid_payload", message=str(exc)[:200])
                return

            if isinstance(msg, SttPartialIn) and topic == TOPIC_STREAM:
                return
            if isinstance(msg, CallAcceptedIn):
                await self.hot_state.transition_call_state(
                    self.call_id, ("ringing", "joined", "answered"), "active"
                )
                await self._send_ctrl("agent.state", turn_epoch=self._active_epoch, state="listening", model_tier="fast")
                if self._greeting_text and not self._greeting_played:
                    self._greeting_played = True
                    self._turn_task = asyncio.create_task(self._play_greeting())
                return
            if isinstance(msg, BargeInIn):
                await self.handle_barge_in(msg.interrupting_utterance_id)
                return
            if isinstance(msg, SttFinalIn):
                # Bump epoch atomically so any prior turn is invalidated cleanly.
                new_epoch = await self.hot_state.bump_epoch_and_mark_barge_in(self.call_id, msg.utterance_id)
                if self._turn_task and not self._turn_task.done():
                    self._turn_task.cancel()
                    await self._clear_audio_queue()
                self._turn_task = asyncio.create_task(self._speak_turn(new_epoch, msg.text))
                return
            if isinstance(msg, ApprovalDecisionIn):
                decided_via = "webrtc_voice" if msg.spoken_confirm else "webrtc_tap"
                await self.store.resolve_approval(self.user_id, msg.approval_id, msg.approve, decided_via=decided_via)
                ap = await self.store.get_approval(self.user_id, msg.approval_id)
                if ap and ap.get("task_id"):
                    await self.store.update_task_status(ap["task_id"], "queued", user_id=self.user_id)
                await self._send_ctrl(
                    "task.update",
                    task_id=(ap or {}).get("task_id") or "",
                    role="pm_supervisor",
                    status="running" if msg.approve else "blocked",
                    summary=f"Approval {msg.approval_id} {'approved' if msg.approve else 'declined'}.",
                )
                return
            if isinstance(msg, TaskCommandIn):
                if msg.action == "status":
                    task = await self.store.get_task(self.user_id, msg.task_id)
                    if task:
                        await self._send_ctrl(
                            "task.update",
                            task_id=task["id"],
                            role=task["owner_role"],
                            status=task["status"],
                            summary=task["title"],
                        )
                else:
                    smap = {"pause": "blocked", "resume": "queued", "cancel": "cancelled"}
                    await self.store.update_task_status(msg.task_id, smap[msg.action], user_id=self.user_id)
                    await self._send_ctrl(
                        "task.update",
                        task_id=msg.task_id,
                        role="pm_supervisor",
                        status=smap[msg.action],
                        summary=f"Task {msg.action} requested via voice.",
                    )
                return
            if isinstance(msg, CallHangupIn):
                self._done.set()

    async def _play_greeting(self) -> None:
        from livekit import rtc

        epoch = await self.hot_state.get_turn_epoch(self.call_id)
        if not self._greeting_frames or not self._greeting_stats:
            loop = asyncio.get_running_loop()
            self._greeting_frames, self._greeting_stats = await loop.run_in_executor(
                None, self.tts.synthesize_frames, self._greeting_text
            )
        self._active_epoch = epoch
        self._active_chunk_id = 1
        self._active_intended_text = self._greeting_text
        self._active_total_audio_ms = self._greeting_stats.audio_ms
        self._active_spoken_started_at = time.monotonic()
        await self._send_ctrl("agent.state", turn_epoch=epoch, state="speaking", model_tier="fast")
        await self._send_ctrl("tts.start", turn_epoch=epoch, chunk_id=1, text=self._greeting_text)
        for pcm_frame in self._greeting_frames:
            if await self.hot_state.get_turn_epoch(self.call_id) != epoch:
                await self._clear_audio_queue()
                raise asyncio.CancelledError()
            if self._audio_source is not None:
                lf = rtc.AudioFrame(
                    data=pcm_frame.tobytes(),
                    sample_rate=TARGET_SAMPLE_RATE,
                    num_channels=1,
                    samples_per_channel=FRAME_SAMPLES,
                )
                await self._audio_source.capture_frame(lf)
            await asyncio.sleep(FRAME_MS / 1000.0 * 0.5)
        await self._send_ctrl("tts.end", turn_epoch=epoch)
        await self._send_ctrl("agent.state", turn_epoch=epoch, state="listening", model_tier="fast")
        self._active_intended_text = ""

    async def run(self) -> None:
        from livekit import rtc

        token = _mint_agent_token(
            self.settings.livekit_api_key,
            self.settings.livekit_api_secret,
            self.room_name,
        )
        ws_url = self.settings.livekit_url.replace("http://", "ws://").replace("https://", "wss://")
        room = rtc.Room()
        self._room = room
        audio_source = rtc.AudioSource(sample_rate=TARGET_SAMPLE_RATE, num_channels=1, queue_size_ms=200)
        self._audio_source = audio_source

        @room.on("data_received")
        def _on_data(packet):
            topic = getattr(packet, "topic", "") or TOPIC_CTRL
            asyncio.create_task(self.handle_data(topic, bytes(packet.data)))

        @room.on("disconnected")
        def _on_disc(_reason=None):
            self._done.set()

        @room.on("participant_disconnected")
        def _on_part_disc(_participant):
            if len(room.remote_participants) == 0:
                self._done.set()

        await room.connect(ws_url, token)
        track = rtc.LocalAudioTrack.create_audio_track("agent-tts", audio_source)
        await room.local_participant.publish_track(
            track,
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
        )
        # Pre-synthesize autonomous callback greeting during ring time (0 ms post-answer latency).
        if self._greeting_text:
            loop = asyncio.get_running_loop()
            try:
                self._greeting_frames, self._greeting_stats = await loop.run_in_executor(
                    None, self.tts.synthesize_frames, self._greeting_text
                )
                log.info("Pre-synthesized greeting call_id=%s audio=%.0fms", self.call_id, self._greeting_stats.audio_ms)
            except Exception as exc:
                log.warning("Greeting pre-synth failed: %s", type(exc).__name__)

        # Never regress answered/declined/timeout/ended back to joined.
        await self.hot_state.transition_call_state(self.call_id, ("ringing",), "joined")
        await self.hot_state.set_call_state(self.call_id, {"worker_joined": "1", "room": self.room_name})
        log.info("Joined LiveKit room=%s call_id=%s", self.room_name, self.call_id)
        try:
            await self._done.wait()
        finally:
            if self._turn_task and not self._turn_task.done():
                self._turn_task.cancel()
            await self._clear_audio_queue()
            await room.disconnect()
            dur = int(time.monotonic() - self._started_at)
            await self.hot_state.set_call_state(self.call_id, {"state": "ended"})
            try:
                async with self.store._pool.connection() as conn:
                    async with conn.cursor() as cur:
                        await cur.execute(
                            """
                            UPDATE callback_audit_logs
                            SET ended_at = NOW(), duration_sec = %s,
                                outcome = CASE WHEN outcome IN ('initiated','answered') THEN 'completed' ELSE outcome END
                            WHERE call_id = %s
                            """,
                            (dur, self.call_id),
                        )
            except Exception as exc:
                log.warning("Failed to finalize callback_audit_logs: %s", type(exc).__name__)
            log.info("Left LiveKit room=%s duration=%ds", self.room_name, dur)


async def _ensure_join_group(hot_state: HotState) -> None:
    try:
        await hot_state.client.xgroup_create(CALL_JOIN_STREAM_KEY, CALL_JOIN_GROUP, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


async def run_voice_worker() -> None:
    settings = load_settings()
    if not settings.livekit_api_key or not settings.livekit_api_secret:
        raise SystemExit("LIVEKIT_API_KEY / LIVEKIT_API_SECRET missing in .env")
    if not settings.redis_url or settings.storage_backend != "postgres":
        raise SystemExit("agent-voice-worker requires STORAGE_BACKEND=postgres and REDIS_URL")

    init_observability(settings, service_name="agent-voice-worker")
    store = PostgresStore(settings.postgres_dsn, settings.vault_key, min_size=1, max_size=4)
    await store.start()
    hot_state = HotState(settings.redis_url)
    await hot_state.start()
    await _ensure_join_group(hot_state)

    tts = PiperTTS(settings.piper_voice_model, settings.piper_voice_config)
    tts.load()

    llm = LLM(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        model_fast=settings.llm_model_fast,
        model_smart=settings.llm_model_smart,
        model_code=settings.llm_model_code,
        model_review=settings.llm_model_review,
        model_reliable=settings.llm_model_reliable,
    )
    memory = MemoryInjector(settings)

    active_calls: dict[str, asyncio.Task] = {}
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    log.info("agent-voice-worker ready (livekit=%s)", settings.livekit_url)
    try:
        while not stop_event.is_set():
            try:
                await hot_state.client.set(VOICE_HEARTBEAT_KEY, str(int(time.time())), ex=VOICE_HEARTBEAT_TTL_SEC)
            except Exception as exc:
                log.warning("Voice heartbeat failed: %s", type(exc).__name__)

            # Prune finished call tasks.
            for cid in [k for k, t in active_calls.items() if t.done()]:
                active_calls.pop(cid, None)

            try:
                entries = await hot_state.client.xreadgroup(
                    groupname=CALL_JOIN_GROUP,
                    consumername="voice-1",
                    streams={CALL_JOIN_STREAM_KEY: ">"},
                    count=2,
                    block=1000,
                )
            except Exception as exc:
                log.warning("calls:join read error: %s", type(exc).__name__)
                await asyncio.sleep(1)
                continue

            for _stream, messages in entries or []:
                for entry_id, fields in messages:
                    call_id = fields.get("call_id", "")
                    room_name = fields.get("room_name", "")
                    user_id = fields.get("user_id", "me")
                    session_id = fields.get("session_id") or f"call_{call_id}"
                    greeting_text = fields.get("greeting_text", "")
                    if call_id and room_name and call_id not in active_calls:
                        cs = CallSession(
                            call_id=call_id,
                            room_name=room_name,
                            user_id=user_id,
                            session_id=session_id,
                            settings=settings,
                            store=store,
                            hot_state=hot_state,
                            llm=llm,
                            memory=memory,
                            tts=tts,
                            greeting_text=greeting_text,
                        )
                        active_calls[call_id] = asyncio.create_task(cs.run())
                    await hot_state.client.xack(CALL_JOIN_STREAM_KEY, CALL_JOIN_GROUP, entry_id)
    finally:
        log.info("agent-voice-worker shutting down")
        for task in active_calls.values():
            task.cancel()
        if active_calls:
            await asyncio.gather(*active_calls.values(), return_exceptions=True)
        await llm.close()
        await hot_state.close()
        await store.close()
        shutdown_observability()


if __name__ == "__main__":
    asyncio.run(run_voice_worker())
