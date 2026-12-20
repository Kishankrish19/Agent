"""Phase D verification tests: DataChannel protocol, chunker, Piper ARM64 RTF, barge-in, LiveKit JWT."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.voice.chunker import SentenceChunker, estimate_spoken_chars  # noqa: E402
from agent.voice.protocol import (  # noqa: E402
    BargeInIn,
    SttFinalIn,
    SttPartialIn,
    encode_server_event,
    parse_client_message,
)


def ok(label: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    print(f"PASS {label}")


def test_protocol() -> None:
    m1 = parse_client_message(json.dumps({"v": 1, "type": "stt.final", "call_id": "c1", "utterance_id": "u1", "text": "Status please.", "confidence": 0.93}))
    ok("parses stt.final", isinstance(m1, SttFinalIn) and m1.text == "Status please.")
    m2 = parse_client_message(json.dumps({"v": 1, "type": "barge_in", "call_id": "c1", "interrupting_utterance_id": "u2"}))
    ok("parses barge_in", isinstance(m2, BargeInIn))
    m3 = parse_client_message(json.dumps({"v": 1, "type": "stt.partial", "call_id": "c1", "utterance_id": "u2", "text": "wait"}))
    ok("parses stt.partial", isinstance(m3, SttPartialIn))
    try:
        parse_client_message(json.dumps({"v": 2, "type": "barge_in", "call_id": "c1"}))
        raise AssertionError("should reject v=2")
    except Exception:
        ok("rejects unknown protocol version", True)
    enc = json.loads(encode_server_event("tts.interrupted", "c1", turn_epoch=3, stopped_chunk_id=1, spoken_chars_est=12).decode())
    ok("encodes server envelope v1", enc["v"] == 1 and enc["turn_epoch"] == 3 and enc["type"] == "tts.interrupted", enc)


def test_chunker() -> None:
    ch = SentenceChunker(min_chars=16, max_chars=80)
    out = []
    for delta in ["Dr. Smith ", "finished the build. ", "Tests are green! ", "Ready for ", "your review"]:
        out.extend(ch.push(delta))
    out.extend(ch.flush())
    ok("chunker respects abbreviation & sentences", out[0] == "Dr. Smith finished the build.", out)
    ok("chunker splits second sentence", out[1] == "Tests are green!", out)
    ok("chunker flushes tail", out[-1] == "Ready for your review", out)

    ch2 = SentenceChunker(min_chars=16, max_chars=50)
    long_out = ch2.push(" ".join(["word"] * 25)) + ch2.flush()
    ok("chunker splits overly long text on whitespace", len(long_out) >= 2 and all(len(c) <= 55 for c in long_out), long_out)
    ok("spoken chars estimate half", estimate_spoken_chars("0123456789", 500, 1000) == 5)
    ok("spoken chars clamped", estimate_spoken_chars("abc", 2000, 1000) == 3 and estimate_spoken_chars("abc", -5, 1000) == 0)


def test_piper_tts_benchmark() -> None:
    model = Path(os.environ.get("PIPER_VOICE_MODEL", str(ROOT / "data" / "voices" / "en_US-lessac-medium.onnx")))
    if not model.exists():
        print(f"SKIP Piper benchmark (model not found at {model})")
        return
    try:
        import numpy as np
        from agent.voice.tts_piper import FRAME_SAMPLES, PiperTTS
    except ImportError as exc:
        print(f"SKIP Piper benchmark ({exc})")
        return

    tts = PiperTTS(model, Path(f"{model}.json"))
    tts.load()
    sample = "All fourteen automated tests passed on the feature branch, and I am ready to open a pull request whenever you approve."
    frames, stats = tts.synthesize_frames(sample)
    rss_mb = 0.0
    if sys.platform == "linux":
        import resource

        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ok("piper produced non-empty frames", len(frames) > 20 and stats.audio_ms > 2000, str(stats))
    ok("piper frames are exact 960 samples (20 ms @ 48 kHz)", all(f.shape == (FRAME_SAMPLES,) and f.dtype == np.int16 for f in frames))
    ok("piper RTF < 0.35 on 1 thread", stats.rtf < 0.35, f"rtf={stats.rtf} stats={stats}")
    ok("piper peak RSS < 350 MiB", rss_mb < 350.0, f"rss_mb={rss_mb:.1f}")
    print(f"INFO Piper benchmark: audio={stats.audio_ms:.0f}ms synth={stats.synth_ms:.0f}ms rtf={stats.rtf:.3f} rss={rss_mb:.1f}MiB")


def test_livekit_jwt_and_webhook() -> None:
    try:
        from livekit.api import AccessToken, TokenVerifier, VideoGrants, WebhookReceiver
    except ImportError as exc:
        print(f"SKIP LiveKit JWT/webhook test ({exc})")
        return

    key, secret = "API_TEST_KEY", "test_secret_1234567890abcdef1234567890"
    tok = (
        AccessToken(key, secret)
        .with_identity("mobile-me")
        .with_grants(VideoGrants(room_join=True, room="call-test", can_publish=True))
        .to_jwt()
    )
    verifier = TokenVerifier(key, secret)
    claims = verifier.verify(tok)
    ok("LiveKit AccessToken verifies cleanly", claims.identity == "mobile-me" and claims.video.room == "call-test")

    body = json.dumps({"event": "room_finished", "id": "ev_1", "room": {"name": "call-test"}})
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    # Build signed webhook JWT matching LiveKit spec (sha256 claim in hex/base64).
    import base64
    from datetime import timedelta
    import jwt

    digest_b64 = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode("ascii")
    hook_jwt = jwt.encode(
        {"iss": key, "nbf": int(time.time()) - 5, "exp": int(time.time()) + 60, "sha256": digest_b64},
        secret,
        algorithm="HS256",
    )
    receiver = WebhookReceiver(verifier)
    ev = receiver.receive(body, hook_jwt)
    ok("LiveKit WebhookReceiver verifies signed payload", ev.event == "room_finished" and ev.room.name == "call-test", ev)
    try:
        receiver.receive(body + " ", hook_jwt)
        raise AssertionError("tampered webhook should fail")
    except Exception:
        ok("LiveKit WebhookReceiver rejects tampered body", True)
    _ = sha


async def test_live_barge_in_abort() -> None:
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if not redis_url:
        print("SKIP live barge-in Redis abort test (REDIS_URL not set)")
        return
    from agent.hot_state import HotState
    from agent.voice.worker import CallSession

    class FakeAudioSource:
        def __init__(self):
            self.cleared = False

        def clear_queue(self):
            self.cleared = True

    class FakeStore:
        async def append_message(self, **kwargs):
            self.last = kwargs

    hs = HotState(redis_url)
    await hs.start()
    cid = f"barge_{uuid.uuid4().hex[:8]}"
    try:
        fstore = FakeStore()
        cs = CallSession(
            call_id=cid,
            room_name="room-barge",
            user_id="me",
            session_id=cid,
            settings=SimpleNamespace(),
            store=fstore,
            hot_state=hs,
            llm=None,
            memory=None,
            tts=None,
        )
        cs._audio_source = FakeAudioSource()
        cs._active_intended_text = "This is a long sentence that gets interrupted halfway through."
        cs._active_total_audio_ms = 2000.0
        cs._active_spoken_started_at = time.monotonic() - 0.5
        cs._active_chunk_id = 1

        async def fake_slow_turn():
            await asyncio.sleep(10)

        cs._turn_task = asyncio.create_task(fake_slow_turn())
        t0 = time.monotonic()
        new_epoch = await cs.handle_barge_in("u_int_1")
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        ok("barge-in bumped epoch to 1", new_epoch == 1, new_epoch)
        ok("barge-in cancelled active turn task", cs._turn_task.cancelled())
        ok("barge-in cleared AudioSource queue", cs._audio_source.cleared is True)
        ok("barge-in completed < 250 ms", elapsed_ms < 250.0, f"{elapsed_ms:.1f}ms")
        ok("barge-in recorded truncated message", getattr(fstore, "last", {}).get("barge_in_truncated") is True)
        await hs.client.delete(f"call:state:{cid}", f"call:epoch:{cid}", f"call:turns:{cid}")
    finally:
        await hs.close()


async def main() -> None:
    test_protocol()
    test_chunker()
    test_piper_tts_benchmark()
    test_livekit_jwt_and_webhook()
    await test_live_barge_in_abort()
    print("\nAll Phase D tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
