"""Sentence-boundary streaming text chunker for low-TTFB Piper TTS."""
from __future__ import annotations

import re

_BOUNDARY_RE = re.compile(r"[.?!:;](?:\s|$)")
_ABBREV_ENDINGS = ("mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "no.")


class SentenceChunker:
    """Buffer streamed LLM text deltas and yield speakable sentence chunks."""

    def __init__(self, min_chars: int = 16, max_chars: int = 140):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buf = ""

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []
        while True:
            chunk = self._pop_one()
            if not chunk:
                break
            out.append(chunk)
        return out

    def flush(self) -> list[str]:
        rem = self._clean(self._buf)
        self._buf = ""
        return [rem] if rem else []

    @staticmethod
    def _clean(text: str) -> str:
        # Strip light markdown punctuation that sounds unnatural in TTS.
        cleaned = re.sub(r"[`*_#]+", "", text)
        return re.sub(r"\s+", " ", cleaned).strip()

    def _pop_one(self) -> str | None:
        if len(self._buf) < self.min_chars:
            return None
        for match in _BOUNDARY_RE.finditer(self._buf):
            end = match.end()
            candidate = self._buf[:end].strip()
            if len(candidate) < self.min_chars:
                continue
            if candidate.lower().endswith(_ABBREV_ENDINGS):
                continue
            self._buf = self._buf[end:].lstrip()
            cleaned = self._clean(candidate)
            if cleaned:
                return cleaned
        if len(self._buf) >= self.max_chars:
            cut = self._buf.rfind(" ", self.min_chars, self.max_chars)
            if cut == -1:
                cut = self.max_chars
            candidate = self._buf[:cut].strip()
            self._buf = self._buf[cut:].lstrip()
            cleaned = self._clean(candidate)
            if cleaned:
                return cleaned
        return None


def estimate_spoken_chars(text: str, elapsed_ms: float, total_audio_ms: float) -> int:
    """Estimate how many characters the user heard before a barge-in cut-off."""
    if not text or elapsed_ms <= 0:
        return 0
    if total_audio_ms <= 0:
        return 0
    ratio = max(0.0, min(1.0, elapsed_ms / total_audio_ms))
    return int(round(len(text) * ratio))
