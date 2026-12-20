"""Single-thread ARM64 Piper ONNX TTS wrapper emitting 48 kHz mono 20 ms int16 frames."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

log = logging.getLogger("agent.voice.tts")

TARGET_SAMPLE_RATE = 48000
FRAME_MS = 20
FRAME_SAMPLES = (TARGET_SAMPLE_RATE * FRAME_MS) // 1000  # 960 samples @ 48 kHz mono


@dataclass
class SynthStats:
    audio_ms: float
    synth_ms: float
    rtf: float
    sample_rate_in: int
    frames: int


def resample_int16_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Zero-dependency linear resampler returning clipped int16 mono PCM."""
    if samples.size == 0 or src_rate == dst_rate:
        return samples.astype(np.int16, copy=False)
    dst_len = max(1, int(round(samples.size * (dst_rate / float(src_rate)))))
    src_x = np.linspace(0.0, float(samples.size - 1), num=samples.size)
    dst_x = np.linspace(0.0, float(samples.size - 1), num=dst_len)
    interp = np.interp(dst_x, src_x, samples.astype(np.float32))
    return np.clip(np.rint(interp), -32768, 32767).astype(np.int16)


def slice_frames(pcm48k: np.ndarray, frame_samples: int = FRAME_SAMPLES) -> list[np.ndarray]:
    """Slice 48 kHz mono int16 PCM into exact 20 ms frames (zero-padding final tail)."""
    if pcm48k.size == 0:
        return []
    frames: list[np.ndarray] = []
    for start in range(0, pcm48k.size, frame_samples):
        chunk = pcm48k[start : start + frame_samples]
        if chunk.size < frame_samples:
            padded = np.zeros(frame_samples, dtype=np.int16)
            padded[: chunk.size] = chunk
            chunk = padded
        frames.append(chunk)
    return frames


class PiperTTS:
    """Single-thread CPU-only Piper ONNX synthesizer pinned to 1 Neoverse-N1 core."""

    def __init__(self, model_path: Path, config_path: Path | None = None):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path else Path(f"{model_path}.json")
        self._voice = None
        self._sample_rate = 22050
        self._resampler = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def load(self) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("ONNXRUNTIME_INTRA_OP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Piper voice model not found: {self.model_path}")

        import onnxruntime as ort
        try:
            from piper_tts import PiperConfig, PiperVoice
        except ImportError:  # pragma: no cover - fallback for piper < 1.9
            from piper import PiperConfig, PiperVoice

        # Build a single 1-thread ORT InferenceSession directly (avoids double-loading the 61 MB model).
        cfg_file = self.config_path if self.config_path.exists() else Path(f"{self.model_path}.json")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_cpu_mem_arena = False
        voice = None
        if cfg_file.exists():
            try:
                import json

                cfg_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
                cfg = PiperConfig.from_dict(cfg_dict)
                session = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                voice = PiperVoice(session=session, config=cfg)
            except Exception as exc:
                log.warning("Direct PiperVoice init failed (%s); falling back to PiperVoice.load", type(exc).__name__)
        if voice is None:
            cfg_arg = str(cfg_file) if cfg_file.exists() else None
            try:
                voice = PiperVoice.load(str(self.model_path), config_path=cfg_arg, use_cuda=False)
            except TypeError:
                voice = PiperVoice.load(str(self.model_path), config_path=cfg_arg)

        self._voice = voice
        self._sample_rate = int(getattr(getattr(voice, "config", None), "sample_rate", 22050))
        try:
            from livekit import rtc

            if self._sample_rate != TARGET_SAMPLE_RATE:
                self._resampler = rtc.AudioResampler(
                    input_rate=self._sample_rate,
                    output_rate=TARGET_SAMPLE_RATE,
                    num_channels=1,
                )
        except ImportError:
            self._resampler = None
        log.info("Loaded Piper voice %s (%d Hz -> %d Hz, 1-thread CPU)", self.model_path.name, self._sample_rate, TARGET_SAMPLE_RATE)

    def _synthesize_raw_int16(self, text: str) -> np.ndarray:
        if self._voice is None:
            raise RuntimeError("PiperTTS.load() must be called first")
        chunks: list[np.ndarray] = []
        # Support piper-tts 1.3–1.9+ AudioChunk iterator AND older raw-bytes iterators.
        for item in self._voice.synthesize(text):
            if hasattr(item, "audio_int16_array"):
                arr = np.asarray(item.audio_int16_array, dtype=np.int16)
            elif hasattr(item, "audio_int16_bytes"):
                arr = np.frombuffer(item.audio_int16_bytes, dtype=np.int16)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                arr = np.frombuffer(item, dtype=np.int16)
            else:
                continue
            if arr.size:
                chunks.append(arr)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

    def _to_48k(self, pcm_in: np.ndarray) -> np.ndarray:
        if pcm_in.size == 0 or self._sample_rate == TARGET_SAMPLE_RATE:
            return pcm_in
        if self._resampler is not None:
            try:
                from livekit import rtc

                in_frame = rtc.AudioFrame(
                    data=pcm_in.tobytes(),
                    sample_rate=self._sample_rate,
                    num_channels=1,
                    samples_per_channel=int(pcm_in.size),
                )
                out_parts = [np.frombuffer(f.data, dtype=np.int16) for f in self._resampler.push(in_frame)]
                out_parts += [np.frombuffer(f.data, dtype=np.int16) for f in self._resampler.flush()]
                if out_parts:
                    return np.concatenate(out_parts)
            except Exception as exc:
                log.debug("AudioResampler fallback to linear interp: %s", type(exc).__name__)
        return resample_int16_linear(pcm_in, self._sample_rate, TARGET_SAMPLE_RATE)

    def synthesize_frames(self, text: str) -> tuple[list[np.ndarray], SynthStats]:
        """Synthesize English text synchronously into 20 ms 48 kHz mono int16 frames."""
        t0 = time.monotonic()
        pcm_in = self._synthesize_raw_int16(text)
        pcm48 = self._to_48k(pcm_in)
        frames = slice_frames(pcm48, FRAME_SAMPLES)
        synth_ms = (time.monotonic() - t0) * 1000.0
        audio_ms = (pcm48.size / float(TARGET_SAMPLE_RATE)) * 1000.0 if pcm48.size else 0.0
        rtf = (synth_ms / audio_ms) if audio_ms > 0 else 0.0
        return frames, SynthStats(
            audio_ms=round(audio_ms, 2),
            synth_ms=round(synth_ms, 2),
            rtf=round(rtf, 4),
            sample_rate_in=self._sample_rate,
            frames=len(frames),
        )

    def iter_frames(self, text: str) -> Iterator[np.ndarray]:
        frames, _ = self.synthesize_frames(text)
        yield from frames
