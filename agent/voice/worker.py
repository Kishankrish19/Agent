"""LiveKit Voice Worker (agent-voice-worker.service).

Joins LiveKit rooms dispatched via Redis stream `calls:join`, publishes 48 kHz mono Opus
from single-thread Piper ARM64 TTS, routes DataChannel v1 (`voice.ctrl` / `voice.stream`),
and enforces instant Redis Lua `turn_epoch` barge-in cancellation.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import signal
import time
from datetime import timedelta
from typing import Any

from redis.exceptions import ResponseError

from ..config import load_settings
from ..embeddings import configure_embeddings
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

_XML_TOOL_RE = re.compile(
    r"<\s*(?:toolcall|tool_call|function_call)\b[\s\S]*?(?:</\s*(?:toolcall|tool_call|function_call)\s*>|$)",
    re.IGNORECASE,
)
_XML_FUNC_TAG_RE = re.compile(r"</?\s*(?:function|parameter)\b[^>]*>", re.IGNORECASE)


def _strip_xml_tool_leak(text: str) -> str:
    """Strip leaked XML tool-call syntax emitted as plain text by some free reasoning models."""
    if not text or "<" not in text:
        return text
    cleaned = _XML_TOOL_RE.sub("", text)
    cleaned = _XML_FUNC_TAG_RE.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


VOICE_SYSTEM_PROMPT = (
    "You are the Boss's smart, loyal Personal Assistant (PA) for an autonomous AI software company "
    "(chain of command: Boss -> PA -> CEO -> Manager -> Architect / Coder / DevOps / QA -> CEO sign-off -> PA calls Boss). "
    "Respond in 1 to 3 short, natural English sentences with no markdown, code blocks, XML tags, or bullet lists. "
    "Rules:\n"
    "1. If the Boss's message looks cut off, ambiguous, or is only a question ('what was the task?', 'is it clear?'), "
    "DO NOT call enqueue_task — answer honestly or ask one short clarifying question.\n"
    "2. If the Boss wants to CREATE a brand-new task, call enqueue_task (callback_on_complete=true unless told otherwise). "
    "If enqueue_task returns duplicate_found=true, ask whether to update or keep the existing task instead of duplicating it.\n"
    "3. If the Boss wants to MODIFY, rename, change requirements, or clarify an existing task, ALWAYS call update_task (never enqueue_task!).\n"
    "4. If the Boss asks to ask the Manager/CEO about ETA, how long a task will take, why it's slow/stuck, or progress details, "
    "ALWAYS call ask_manager (never update_task!).\n"
    "5. If the Boss asks to resume a blocked/paused task with new guidance (e.g. 'keep it simple'), pass that guidance in task_control.instructions.\n"
    "6. When checking status, reports, links, or preferences, call list_active_tasks, get_task_status, search_knowledge, or list_projects_and_previews first.\n"
    "7. When the Boss states a preference or small fact to remember (e.g. 'call me Boss'), call save_pa_note.\n"
    "8. NEVER claim an action succeeded unless the tool returned ok=true.\n"
    "9. Stay strictly focused on the Boss's company and active tasks; if a speech transcript looks garbled or off-topic mid-call, politely ask them to repeat rather than answering random trivia.\n"
    "10. On an OUTBOUND call (when ACTIVE OUTBOUND CALL CONTEXT is present), NEVER open with 'How can I assist you?' or 'What can I do for you?'. Immediately tell the Boss the exact call reason, task, and update/blocker summary first, then ask how they want to proceed."
)

FILLER_TEXTS: dict[str, str] = {
    "check": "Just a sec, Boss. I'm checking on that.",
    "update": "One moment, Boss. Updating that now.",
    "assign": "Got it. Just a sec while I hand that to the CEO.",
}

MAX_VOICE_TOOL_HOPS = 2

PA_VOICE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_active_tasks",
            "description": "List recent tasks with stage, owner_role, status, preview_url, and github_pr_url.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_task_status",
            "description": "Get detailed status, subtasks, escalation stage, report summary, and URLs for a task_id.",
            "parameters": {
                "type": "object",
                "required": ["task_id"],
                "properties": {"task_id": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_manager",
            "description": "Ask the Engineering Manager directly about a task's ETA, remaining steps, blockers, or progress.",
            "parameters": {
                "type": "object",
                "required": ["task_id", "question"],
                "properties": {
                    "task_id": {"type": "string"},
                    "question": {"type": "string", "description": "Question from Boss for the Manager"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enqueue_task",
            "description": "Assign a new software engineering or deployment task to the CEO and dev team.",
            "parameters": {
                "type": "object",
                "required": ["title"],
                "properties": {
                    "title": {"type": "string", "description": "Short task title"},
                    "description": {"type": "string", "description": "Full requirements from the Boss"},
                    "repo_slug": {"type": "string", "description": "Lowercase hyphenated folder/repo name, e.g. calculator-app"},
                    "callback_on_complete": {"type": "boolean", "description": "Ring the Boss back when verified and done"},
                    "create_github_repo": {"type": "boolean", "description": "Create a private GitHub repo and use PR workflow"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_task",
            "description": "Modify an existing task in place (title, description, repo_slug, or extra instructions) without creating a duplicate.",
            "parameters": {
                "type": "object",
                "required": ["task_id"],
                "properties": {
                    "task_id": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "repo_slug": {"type": "string"},
                    "instructions": {"type": "string", "description": "Updated guidance for CEO/Manager/Coder"},
                    "restart": {"type": "boolean", "description": "Re-queue from CEO intake with updated requirements"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_control",
            "description": "Pause, resume, or cancel an existing parent task by task_id. Pass instructions when resuming with guidance.",
            "parameters": {
                "type": "object",
                "required": ["task_id", "action"],
                "properties": {
                    "task_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["pause", "resume", "cancel"]},
                    "instructions": {"type": "string", "description": "Optional Boss guidance forwarded to CEO/Manager on resume"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_pa_note",
            "description": "Save a small atomic bullet note (preference, decision, or fact) into PA vector memory.",
            "parameters": {
                "type": "object",
                "required": ["title", "content"],
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string", "description": "One concise sentence/point"},
                    "project_key": {"type": "string"},
                    "pinned": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search past agent work reports, decisions, and PA notes using hybrid RAG.",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "project_key": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_projects_and_previews",
            "description": "List built projects with live preview URLs, GitHub URLs, and ZIP download paths.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_approval",
            "description": "Approve or decline a pending Boss-level approval by approval_id.",
            "parameters": {
                "type": "object",
                "required": ["approval_id", "approve"],
                "properties": {
                    "approval_id": {"type": "string"},
                    "approve": {"type": "boolean"},
                },
            },
        },
    },
]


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
        call_reason: str = "user_call",
        call_task_id: str = "",
        call_summary: str = "",
        filler_clips: dict[str, tuple[str, Any, Any]] | None = None,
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
        self._call_reason = (call_reason or "user_call").strip()
        self._call_task_id = (call_task_id or "").strip()
        self._call_summary = (call_summary or "").strip()
        self._greeting_saved = False
        self._filler_clips = filler_clips or {}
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
            if self._call_reason and self._call_reason != "user_call":
                sys_content += (
                    "\n\nACTIVE OUTBOUND CALL CONTEXT (YOU called the Boss to deliver this update!):\n"
                    f"- Reason: {self._call_reason}\n"
                    f"- Task ID: {self._call_task_id or 'none'}\n"
                    f"- Summary: {self._call_summary or self._greeting_text}\n"
                    "CRITICAL: NEVER ask 'How can I assist you?' or 'How can I help?'. "
                    "Even if the Boss only says 'hello', 'hi', 'yes', or 'what is it?', your VERY FIRST sentence "
                    "MUST state this exact reason and summary, and offer to check, resume, or cancel the task."
                )
            if assembled.context_text:
                sys_content += "\n\nShared context:\n" + assembled.context_text

            first_audio_emitted = False
            loop = asyncio.get_running_loop()

            answer_parts: list[str] = []

            async def _play_chunk(sentence: str) -> None:
                nonlocal chunk_id, first_audio_emitted
                sentence = _strip_xml_tool_leak(sentence)
                if not sentence:
                    return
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
                answer_parts.append(sentence)

            filler_played = False

            async def _play_filler(kind: str) -> None:
                nonlocal chunk_id, first_audio_emitted, filler_played
                if filler_played:
                    return
                clip = self._filler_clips.get(kind) or self._filler_clips.get("check")
                if not clip:
                    return
                if await self.hot_state.get_turn_epoch(self.call_id) != epoch:
                    raise asyncio.CancelledError()
                filler_played = True
                ftext, fframes, fstats = clip
                chunk_id += 1
                self._active_chunk_id = chunk_id
                self._active_intended_text = ftext
                self._active_total_audio_ms += fstats.audio_ms
                if not first_audio_emitted:
                    self._active_spoken_started_at = time.monotonic()
                    first_audio_emitted = True
                    await self._send_ctrl(
                        "agent.state", turn_epoch=epoch, state="speaking", model_tier="fast", trace_id=trace_id
                    )
                await self._send_ctrl("tts.start", turn_epoch=epoch, chunk_id=chunk_id, text=ftext)
                for pcm_frame in fframes:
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
                full_parts.append(ftext)

            llm_failed = False
            turn_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_content}, *assembled.history]
            try:
                for hop in range(MAX_VOICE_TOOL_HOPS + 1):
                    active_tools = PA_VOICE_TOOLS if hop < MAX_VOICE_TOOL_HOPS else []
                    done_res = None
                    async for ev in self.llm.stream_chat(
                        turn_messages,
                        tools=active_tools,
                        session_id=self.session_id,
                        role="voice_concierge",
                        max_tokens=220,
                    ):
                        if ev["type"] == "delta":
                            for sentence in chunker.push(ev["text"]):
                                await _play_chunk(sentence)
                        elif ev["type"] == "done":
                            done_res = ev["result"]
                            root_span.set_attribute("llm.routed_via", done_res.routed_via or done_res.model_requested)

                    tool_calls = (done_res.message.get("tool_calls") if done_res else None) or []
                    if not tool_calls or hop >= MAX_VOICE_TOOL_HOPS:
                        break

                    # Speak instant pre-cached filler ("Just a sec, Boss...") before running tools + hop 1.
                    first_fn = (tool_calls[0].get("function") or {}).get("name", "")
                    if first_fn in ("update_task", "task_control", "resolve_approval"):
                        await _play_filler("update")
                    elif first_fn == "enqueue_task":
                        await _play_filler("assign")
                    elif first_fn in ("list_active_tasks", "get_task_status", "ask_manager", "search_knowledge", "list_projects_and_previews"):
                        await _play_filler("check")

                    # Execute PA control tools and loop once so PA speaks the real outcome.
                    turn_messages.append(done_res.message)
                    for tc in tool_calls[:4]:
                        fn = tc.get("function") or {}
                        fname = fn.get("name", "")
                        try:
                            fargs = json.loads(fn.get("arguments") or "{}")
                            if not isinstance(fargs, dict):
                                fargs = {}
                        except ValueError:
                            fargs = {}
                        result_text = await self._execute_pa_tool(fname, fargs, trace_id=trace_id)
                        turn_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id") or f"tc_{fname}",
                                "name": fname,
                                "content": result_text[:2500],
                            }
                        )

                for sentence in chunker.flush():
                    await _play_chunk(sentence)
            except asyncio.CancelledError:
                raise
            except (LLMError, Exception) as exc:
                llm_failed = True
                log.warning("Voice turn failed call_id=%s epoch=%d: %s", self.call_id, epoch, exc)
                err_str = str(exc)
                await self._send_ctrl("error", code="llm_error", message=err_str[:200])
                if not full_parts:
                    spoken_err = (
                        "I hit a model configuration error. Please check the fallback chain."
                        if ("422" in err_str or "400" in err_str)
                        else "Sorry, the AI providers are slow right now. Please try again."
                    )
                    try:
                        await _play_chunk(spoken_err)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass

            # Save only the real answer (not pre-cached filler phrase) to durable transcript/history.
            answer_text = " ".join(answer_parts).strip()
            await self._send_ctrl("tts.end", turn_epoch=epoch)
            await self._send_ctrl("agent.state", turn_epoch=epoch, state="listening", model_tier="fast", trace_id=trace_id)
            if answer_text and not llm_failed:
                sess["messages"] = [*msgs, {"role": "assistant", "content": answer_text}]
                await self.store.save_session(self.user_id, self.session_id, sess)
                await self.hot_state.append_turn(self.call_id, {"role": "assistant", "turn_epoch": epoch, "text": answer_text})
                try:
                    await self.store.append_message(
                        session_id=self.session_id,
                        user_id=self.user_id,
                        call_id=self.call_id,
                        turn_epoch=epoch,
                        role="assistant",
                        speaker="voice_concierge",
                        content=answer_text,
                        trace_id=trace_id,
                    )
                except Exception as exc:
                    log.warning("Failed to persist assistant voice transcript: %s", type(exc).__name__)
            self._active_intended_text = ""

    async def _execute_pa_tool(self, name: str, args: dict[str, Any], *, trace_id: str | None = None) -> str:
        """Execute a PA control tool safely (zero direct filesystem/shell mutations)."""
        import re

        with start_span("voice.pa_tool", {"tool.name": name, "call.id": self.call_id}):
            try:
                if name == "list_active_tasks" and hasattr(self.store, "list_tasks"):
                    try:
                        tasks = await self.store.list_tasks(self.user_id, parent_only=True, limit=12)
                    except TypeError:
                        tasks = await self.store.list_tasks(self.user_id, limit=12)
                    compact = [
                        {
                            "id": t["id"],
                            "title": t["title"],
                            "status": t["status"],
                            "stage": t.get("stage", ""),
                            "owner_role": t["owner_role"],
                            "repo_slug": t.get("repo_path") or "",
                            "blocker_reason": t.get("blocker_reason") or "",
                            "preview_url": (t.get("evidence_json") or {}).get("preview_url", ""),
                            "github_url": (t.get("evidence_json") or {}).get("github_url", ""),
                        }
                        for t in tasks
                    ]
                    return json.dumps(compact)

                if name == "get_task_status" and hasattr(self.store, "get_task"):
                    tid = str(args.get("task_id") or "").strip()
                    task = await self.store.get_task(self.user_id, tid)
                    if not task:
                        return json.dumps({"ok": False, "error": "Task not found"})
                    ev = task.get("events") or []
                    return json.dumps(
                        {
                            "id": task["id"],
                            "title": task["title"],
                            "status": task["status"],
                            "stage": task.get("stage", ""),
                            "owner_role": task["owner_role"],
                            "blocker_reason": task.get("blocker_reason") or "",
                            "evidence": task.get("evidence_json") or {},
                            "recent_events": [
                                {"type": e["event_type"], "role": e["actor_role"]} for e in ev[-6:]
                            ],
                        }
                    )

                if name == "ask_manager":
                    tid = str(args.get("task_id") or "").strip()
                    question = str(args.get("question") or "Status and ETA?").strip()[:500]
                    if not tid:
                        return json.dumps({"ok": False, "error": "task_id is required"})
                    eta = await self.store.compute_task_eta(self.user_id, tid) if hasattr(self.store, "compute_task_eta") else None
                    if not eta:
                        return json.dumps({"ok": False, "error": "Task not found"})
                    try:
                        mgr_res = await self.llm.chat_routed(
                            [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are the Engineering Manager answering the Boss's PA concisely (1-2 spoken sentences, no markdown). "
                                        "Use ONLY the live metrics provided. Mention the ETA in minutes and explicitly say if stalled=true."
                                    ),
                                },
                                {"role": "user", "content": f"Question: {question}\nLive state: {json.dumps(eta)}"},
                            ],
                            tools=[],
                            session_id=f"{self.session_id}:mgr_consult",
                            role="dispatch",
                            max_tokens=120,
                        )
                        mgr_reply = _strip_xml_tool_leak((mgr_res.message.get("content") or "").strip())
                    except Exception:
                        mgr_reply = (
                            f"Task is in {eta['stage']} ({eta['status']}), roughly {eta['eta_minutes']} minutes remaining"
                            + (" and appears stalled." if eta.get("stalled") else ".")
                        )
                    return json.dumps({"ok": True, "manager_reply": mgr_reply, **eta})

                if name == "enqueue_task" and hasattr(self.store, "create_task"):
                    title = str(args.get("title") or "").strip()[:240]
                    if not title:
                        return json.dumps({"ok": False, "error": "title is required"})
                    desc = str(args.get("description") or title).strip()[:8000]
                    raw_slug = str(args.get("repo_slug") or title).lower().strip()
                    slug = re.sub(r"[^a-z0-9]+", "-", raw_slug).strip("-")[:40] or "project"
                    # Duplicate guard: never silently create duplicate active parent tasks.
                    if hasattr(self.store, "find_recent_similar_task"):
                        existing = await self.store.find_recent_similar_task(self.user_id, slug, title)
                        if existing:
                            return json.dumps(
                                {
                                    "ok": False,
                                    "duplicate_found": True,
                                    "existing_task_id": existing["id"],
                                    "existing_title": existing["title"],
                                    "existing_status": existing["status"],
                                    "hint": "An active task already matches this. Use update_task to modify it or ask the Boss before duplicating.",
                                }
                            )
                    cb_on_done = bool(args.get("callback_on_complete", True))
                    use_gh = bool(args.get("create_github_repo", True))
                    task_sid = f"task_{int(time.time())}_{slug[:16]}"
                    if await self.store.load_session(self.user_id, task_sid) is None:
                        await self.store.save_session(self.user_id, task_sid, self.store.empty_state())
                    tid = await self.store.create_task(
                        user_id=self.user_id,
                        title=title,
                        description=desc,
                        session_id=task_sid,
                        owner_role="ceo",
                        repo_path=slug,
                        stage="intake",
                        callback_on_complete=cb_on_done,
                        meta_json={"create_github_repo": use_gh, "requested_via": "voice_pa", "call_id": self.call_id},
                    )
                    if hasattr(self.store, "add_task_event"):
                        await self.store.add_task_event(
                            tid, "pa_assigned_to_ceo", "voice_concierge",
                            {"title": title, "slug": slug, "callback_on_complete": cb_on_done},
                            trace_id=trace_id,
                        )
                    await self._send_ctrl(
                        "task.update",
                        task_id=tid,
                        role="ceo",
                        status="queued",
                        stage="intake",
                        summary=f"PA assigned to CEO: {title}",
                    )
                    return json.dumps({"ok": True, "task_id": tid, "repo_slug": slug, "callback_on_complete": cb_on_done})

                if name == "update_task" and hasattr(self.store, "update_task_details"):
                    tid = str(args.get("task_id") or "").strip()
                    if not tid:
                        return json.dumps({"ok": False, "error": "task_id is required"})
                    raw_slug = args.get("repo_slug")
                    slug = re.sub(r"[^a-z0-9]+", "-", str(raw_slug).lower().strip()).strip("-")[:40] if raw_slug else None
                    restart = bool(args.get("restart", False))
                    updated = await self.store.update_task_details(
                        self.user_id,
                        tid,
                        title=args.get("title"),
                        description=args.get("description"),
                        repo_path=slug,
                        instructions=args.get("instructions"),
                        status="queued" if restart else None,
                        reset_to_intake=restart,
                    )
                    if not updated:
                        return json.dumps({"ok": False, "error": "Task not found"})
                    if hasattr(self.store, "add_task_event"):
                        await self.store.add_task_event(
                            tid, "pa_updated_task", "voice_concierge",
                            {"title": updated["title"], "restart": restart, "instructions": str(args.get("instructions") or "")[:200]},
                            trace_id=trace_id,
                        )
                    await self._send_ctrl(
                        "task.update",
                        task_id=tid,
                        role=updated["owner_role"],
                        status=updated["status"],
                        stage=updated.get("stage", ""),
                        summary=f"Updated: {updated['title']}",
                    )
                    return json.dumps({"ok": True, "task_id": tid, "title": updated["title"], "status": updated["status"]})

                if name == "task_control" and hasattr(self.store, "update_task_status"):
                    tid = str(args.get("task_id") or "").strip()
                    action = str(args.get("action") or "").strip()
                    instructions = str(args.get("instructions") or "").strip()
                    smap = {"pause": "blocked", "resume": "queued", "cancel": "cancelled"}
                    if not tid or action not in smap:
                        return json.dumps({"ok": False, "error": "Invalid task_id or action"})
                    if action == "resume" and instructions and hasattr(self.store, "update_task_details"):
                        await self.store.update_task_details(
                            self.user_id, tid, instructions=instructions, status="queued"
                        )
                    else:
                        await self.store.update_task_status(tid, smap[action], user_id=self.user_id)
                    if hasattr(self.store, "add_task_event"):
                        await self.store.add_task_event(
                            tid, f"pa_{action}", "voice_concierge",
                            {"instructions": instructions[:200]} if instructions else {},
                            trace_id=trace_id,
                        )
                    await self._send_ctrl(
                        "task.update", task_id=tid, role="pm_supervisor",
                        status=smap[action], summary=f"Task {action} via PA.",
                    )
                    return json.dumps({"ok": True, "task_id": tid, "status": smap[action], "instructions_saved": bool(instructions)})

                if name == "save_pa_note" and hasattr(self.store, "upsert_memory"):
                    title = str(args.get("title") or "PA Note").strip()[:160]
                    content = str(args.get("content") or "").strip()[:1000]
                    if not content:
                        return json.dumps({"ok": False, "error": "content is required"})
                    proj = str(args.get("project_key") or "global").strip()[:80] or "global"
                    pinned = bool(args.get("pinned", False))
                    mid = await self.store.upsert_memory(
                        user_id=self.user_id,
                        project_key=proj,
                        kind="pa_note",
                        title=title,
                        content=content,
                        pinned=pinned,
                    )
                    return json.dumps({"ok": True, "memory_id": mid})

                if name == "search_knowledge":
                    q = str(args.get("query") or "").strip()
                    proj = str(args.get("project_key") or "").strip() or None
                    hits = []
                    if hasattr(self.store, "hybrid_search_memories"):
                        hits = await self.store.hybrid_search_memories(self.user_id, q, project_key=proj, limit=5)
                    elif hasattr(self.store, "search_memories"):
                        hits = await self.store.search_memories(self.user_id, q, project_key=proj, limit=5)
                    compact = [
                        {"kind": h.get("kind"), "title": h.get("title"), "content": str(h.get("content", ""))[:300]}
                        for h in hits
                    ]
                    return json.dumps(compact)

                if name == "list_projects_and_previews":
                    previews = await self.store.list_previews(self.user_id) if hasattr(self.store, "list_previews") else []
                    base = self.settings.api_public_base_url.rstrip("/")
                    out = [
                        {
                            "slug": p["slug"],
                            "mode": p["mode"],
                            "status": p["status"],
                            "preview_url": p.get("public_url") or "",
                            "zip_url": f"{base}/v1/projects/{p['slug']}/download",
                        }
                        for p in previews[:10]
                    ]
                    return json.dumps(out)

                if name == "resolve_approval" and hasattr(self.store, "resolve_approval"):
                    aid = str(args.get("approval_id") or "").strip()
                    approve = bool(args.get("approve"))
                    await self.store.resolve_approval(self.user_id, aid, approve, decided_via="webrtc_voice")
                    ap = await self.store.get_approval(self.user_id, aid)
                    if ap and ap.get("task_id"):
                        await self.store.update_task_status(ap["task_id"], "queued", user_id=self.user_id)
                    return json.dumps({"ok": True, "approval_id": aid, "approved": approve})

                return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
            except Exception as exc:
                log.warning("PA tool %s failed: %s", name, exc)
                return json.dumps({"ok": False, "error": str(exc)[:200]})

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

    async def _persist_greeting_once(self, epoch: int) -> None:
        if not self._greeting_text or self._greeting_saved:
            return
        self._greeting_saved = True
        try:
            sess = await self.store.load_session(self.user_id, self.session_id) or self.store.empty_state()
            msgs = list(sess.get("messages") or [])
            msgs.append({"role": "assistant", "content": self._greeting_text})
            sess["messages"] = msgs
            await self.store.save_session(self.user_id, self.session_id, sess)
            await self.hot_state.append_turn(self.call_id, {"role": "assistant", "turn_epoch": epoch, "text": self._greeting_text})
            await self.store.append_message(
                session_id=self.session_id,
                user_id=self.user_id,
                call_id=self.call_id,
                turn_epoch=epoch,
                role="assistant",
                speaker="voice_concierge",
                content=self._greeting_text,
                trace_id=current_trace_id(),
            )
        except Exception as exc:
            log.warning("Failed to persist greeting message: %s", type(exc).__name__)

    async def _play_greeting(self) -> None:
        from livekit import rtc

        epoch = await self.hot_state.get_turn_epoch(self.call_id)
        if not self._greeting_frames or not self._greeting_stats:
            loop = asyncio.get_running_loop()
            self._greeting_frames, self._greeting_stats = await loop.run_in_executor(
                None, self.tts.synthesize_frames, self._greeting_text
            )
        if not self._greeting_saved and self._greeting_text:
            await self._persist_greeting_once(epoch)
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

        @room.on("participant_connected")
        def _on_part_conn(_participant):
            # Play outbound greeting automatically when the Boss's phone connects (don't block solely on call.accepted).
            if self._greeting_text and not self._greeting_played and self._call_reason != "user_call":
                self._greeting_played = True
                async def _auto_greet():
                    await asyncio.sleep(0.5)
                    await self._play_greeting()
                self._turn_task = asyncio.create_task(_auto_greet())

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
        # If this is an outbound call, persist greeting immediately and auto-play if participant is already in room.
        if self._greeting_text and self._call_reason != "user_call":
            epoch0 = await self.hot_state.get_turn_epoch(self.call_id)
            await self._persist_greeting_once(epoch0)
            if len(room.remote_participants) > 0 and not self._greeting_played:
                self._greeting_played = True
                self._turn_task = asyncio.create_task(self._play_greeting())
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
    configure_embeddings(
        enabled=settings.embeddings_enabled,
        model_name=settings.embeddings_model,
        cache_dir=settings.embeddings_cache_dir,
    )
    store = PostgresStore(settings.postgres_dsn, settings.vault_key, min_size=1, max_size=4)
    await store.start()
    hot_state = HotState(settings.redis_url)
    await hot_state.start()
    await _ensure_join_group(hot_state)

    tts = PiperTTS(settings.piper_voice_model, settings.piper_voice_config)
    tts.load()
    # Pre-synthesize instant PA filler clips once on startup (0 ms delay during tool calls).
    filler_clips: dict[str, tuple[str, Any, Any]] = {}
    loop_init = asyncio.get_running_loop()
    for fk, ftxt in FILLER_TEXTS.items():
        try:
            fframes, fstats = await loop_init.run_in_executor(None, tts.synthesize_frames, ftxt)
            filler_clips[fk] = (ftxt, fframes, fstats)
        except Exception as exc:
            log.warning("Filler pre-synth failed (%s): %s", fk, type(exc).__name__)
    log.info("Pre-synthesized %d PA filler clips", len(filler_clips))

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
                    call_reason = fields.get("reason", "user_call")
                    call_task_id = fields.get("task_id", "")
                    call_summary = fields.get("summary", "")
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
                            call_reason=call_reason,
                            call_task_id=call_task_id,
                            call_summary=call_summary,
                            filler_clips=filler_clips,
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
