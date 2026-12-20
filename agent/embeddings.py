"""Lazy single-thread local CPU embeddings via fastembed (BAAI/bge-small-en-v1.5, 384-dim).

Reuses the onnxruntime installation already used by Piper TTS.
Degrades gracefully to None when EMBEDDINGS_ENABLED=false or fastembed is unavailable.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Sequence

log = logging.getLogger("agent.embeddings")

EMBEDDING_DIM = 384

_lock = threading.Lock()
_model = None
_model_id = ""
_enabled = False
_cache_dir: Path | None = None
_failed = False


def configure_embeddings(*, enabled: bool, model_name: str, cache_dir: Path) -> None:
    global _enabled, _model_id, _cache_dir, _failed
    _enabled = bool(enabled)
    _model_id = (model_name or "BAAI/bge-small-en-v1.5").strip()
    _cache_dir = Path(cache_dir)
    _failed = False


def vector_literal(vec: Sequence[float] | None) -> str | None:
    """Format a float vector into PostgreSQL pgvector text literal '[0.1,0.2,...]'."""
    if not vec:
        return None
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _get_model():
    global _model, _failed
    if not _enabled or _failed:
        return None
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        if _failed:
            return None
        try:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("ONNXRUNTIME_INTRA_OP_NUM_THREADS", "1")
            from fastembed import TextEmbedding

            if _cache_dir is not None:
                _cache_dir.mkdir(parents=True, exist_ok=True)
            _model = TextEmbedding(
                model_name=_model_id,
                threads=1,
                cache_dir=str(_cache_dir) if _cache_dir else None,
            )
            log.info("Loaded local embedding model %s (dim=%d, 1-thread CPU)", _model_id, EMBEDDING_DIM)
            return _model
        except Exception as exc:
            log.warning("Local embeddings disabled (%s): %s", type(exc).__name__, exc)
            _failed = True
            return None


def embed_text_sync(text: str) -> list[float] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    model = _get_model()
    if model is None:
        return None
    try:
        # Clamp oversized text so CPU embedding stays sub-50ms on ARM64.
        vec = next(iter(model.embed([raw[:2000]])))
        out = [float(x) for x in vec]
        return out if len(out) == EMBEDDING_DIM else None
    except Exception as exc:
        log.warning("Embedding computation failed: %s", type(exc).__name__)
        return None


async def embed_text_async(text: str) -> list[float] | None:
    if not _enabled or _failed or not (text or "").strip():
        return None
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, embed_text_sync, text)


def rrf_fuse(
    fts_rows: list[dict],
    vec_rows: list[dict],
    *,
    limit: int = 8,
    k: int = 60,
) -> list[dict]:
    """Reciprocal Rank Fusion over lexical FTS hits and pgvector cosine hits."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for rank, row in enumerate(fts_rows):
        rid = str(row["id"])
        items[rid] = row
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
    for rank, row in enumerate(vec_rows):
        rid = str(row["id"])
        items.setdefault(rid, row)
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    out = []
    for rid, score in ordered[:limit]:
        entry = dict(items[rid])
        entry["rrf_score"] = round(score, 5)
        out.append(entry)
    return out
