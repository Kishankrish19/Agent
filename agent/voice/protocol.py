"""DataChannel v1 envelopes for LiveKit voice control (voice.ctrl) and streaming (voice.stream)."""
from __future__ import annotations

import json
import time
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter

TOPIC_CTRL = "voice.ctrl"
TOPIC_STREAM = "voice.stream"
CALL_JOIN_STREAM_KEY = "calls:join"
CALL_JOIN_GROUP = "voice-workers"
VOICE_HEARTBEAT_KEY = "presence:voice_worker"
VOICE_HEARTBEAT_TTL_SEC = 30


def now_ms() -> int:
    return int(time.time() * 1000)


# --- Client -> Server --------------------------------------------------------
class CallAcceptedIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["call.accepted"]
    call_id: str
    ts_ms: int = Field(default_factory=now_ms)


class SttFinalIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["stt.final"]
    call_id: str
    utterance_id: str
    text: str = Field(min_length=1, max_length=4000)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    ts_ms: int = Field(default_factory=now_ms)


class SttPartialIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["stt.partial"]
    call_id: str
    utterance_id: str
    text: str = Field(max_length=4000)
    ts_ms: int = Field(default_factory=now_ms)


class BargeInIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["barge_in"]
    call_id: str
    interrupting_utterance_id: str = ""
    ts_ms: int = Field(default_factory=now_ms)


class ApprovalDecisionIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["approval.decision"]
    call_id: str
    approval_id: str
    approve: bool
    spoken_confirm: bool = False
    ts_ms: int = Field(default_factory=now_ms)


class TaskCommandIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["task.command"]
    call_id: str
    task_id: str
    action: Literal["pause", "resume", "cancel", "status"]
    ts_ms: int = Field(default_factory=now_ms)


class CallHangupIn(BaseModel):
    v: Literal[1] = 1
    type: Literal["call.hangup"]
    call_id: str
    ts_ms: int = Field(default_factory=now_ms)


ClientMessage = Union[
    CallAcceptedIn,
    SttFinalIn,
    SttPartialIn,
    BargeInIn,
    ApprovalDecisionIn,
    TaskCommandIn,
    CallHangupIn,
]
_CLIENT_ADAPTER = TypeAdapter(ClientMessage)


def parse_client_message(raw: bytes | str) -> ClientMessage:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    data = json.loads(raw)
    return _CLIENT_ADAPTER.validate_python(data)


# --- Server -> Client helpers ------------------------------------------------
def encode_server_event(event_type: str, call_id: str, **fields: Any) -> bytes:
    payload = {"v": 1, "type": event_type, "call_id": call_id, "ts_ms": now_ms(), **fields}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")
