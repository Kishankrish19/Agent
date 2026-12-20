"""OpenTelemetry setup, secret redaction, and lightweight PostgreSQL span sink."""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator

log = logging.getLogger("agent.observability")

_IGNORED_HTTP_PATHS = frozenset({"/health", "/health/ready"})
_IGNORED_SPAN_NAMES = frozenset({"GET /health", "GET /health/ready", "HEAD /health", "HEAD /health/ready"})

_SECRET_KEY_PARTS = (
    "authorization",
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "credential",
    "vault",
    "dsn",
    "private_key",
)

_SECRET_VALUE_PATTERNS = (
    re.compile(r"Bearer\s+\S+", re.IGNORECASE),
    re.compile(r"freellm[A-Za-z0-9_-]{8,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bah-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{12,}"),
    re.compile(r"(postgres(?:ql)?|redis|rediss)://[^/\s]*@", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)

REDACTED = "[REDACTED]"


def _is_secret_key(key: str) -> bool:
    lower = key.lower()
    # Preserve numeric token-count telemetry (e.g. memory.used_tokens, llm.total_tokens).
    if lower.endswith(("_tokens", ".tokens", "token_count", "tokens_used")):
        return False
    return any(part in lower for part in _SECRET_KEY_PARTS)


def redact_value(value: Any, max_len: int = 500) -> Any:
    """Recursively mask secret values inside strings, dicts, and lists."""
    if isinstance(value, dict):
        return redact_dict(value, max_len=max_len)
    if isinstance(value, (list, tuple)):
        return [redact_value(item, max_len=max_len) for item in value]
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        out = value
        for pat in _SECRET_VALUE_PATTERNS:
            out = pat.sub(REDACTED, out)
        return out[:max_len]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_value(str(value), max_len=max_len)


def redact_dict(data: dict[str, Any] | None, max_len: int = 500) -> dict[str, Any]:
    """Return a copy of data with secret keys and secret-shaped values masked."""
    if not data:
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in data.items():
        key = str(k)
        if _is_secret_key(key):
            cleaned[key] = REDACTED
        else:
            cleaned[key] = redact_value(v, max_len=max_len)
    return cleaned


def _json_safe_attrs(attributes: Any) -> dict[str, Any]:
    if not attributes:
        return {}
    raw = {str(k): v for k, v in dict(attributes).items()}
    return redact_dict(raw)


class _NoOpSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def record_exception(self, exc: BaseException) -> None:
        pass

    def set_status(self, status: Any, description: str | None = None) -> None:
        pass


try:
    from opentelemetry import trace as _otel_trace
    from opentelemetry.sdk.resources import Resource as _OtelResource
    from opentelemetry.sdk.trace import (
        SpanProcessor as _SpanProcessor,
        TracerProvider as _TracerProvider,
    )
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor as _BatchSpanProcessor,
        SpanExporter as _SpanExporter,
        SpanExportResult as _SpanExportResult,
    )
    from opentelemetry.trace import Status as _Status, StatusCode as _StatusCode

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when SDK not installed
    _otel_trace = None
    _OTEL_AVAILABLE = False


class PostgresSpanExporter(_SpanExporter if _OTEL_AVAILABLE else object):
    """Non-blocking bounded queue exporter writing sanitized spans into otel_spans.

    Drops oldest items on backpressure and swallows DB failures so tracing never
    delays voice or tool execution.
    """

    def __init__(self, dsn: str, service_name: str, max_queue_size: int = 2048):
        self._dsn = dsn
        self._service_name = service_name
        self._queue: queue.Queue[tuple] = queue.Queue(maxsize=max_queue_size)
        self._dropped = 0
        self._lock = threading.Lock()
        self._conn = None

    @property
    def dropped_count(self) -> int:
        return self._dropped

    def _enqueue(self, row: tuple) -> None:
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._dropped += 1
            try:
                self._queue.put_nowait(row)
            except queue.Full:
                self._dropped += 1

    def _span_to_row(self, span: Any) -> tuple:
        ctx = span.get_span_context()
        parent = span.parent
        trace_id = f"{ctx.trace_id:032x}" if ctx else ""
        span_id = f"{ctx.span_id:016x}" if ctx else ""
        parent_id = f"{parent.span_id:016x}" if parent else None
        start_ns = int(span.start_time or 0)
        end_ns = int(span.end_time or start_ns)
        duration_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
        status_name = getattr(getattr(span, "status", None), "status_code", None)
        status = getattr(status_name, "name", "UNSET")
        attrs = _json_safe_attrs(getattr(span, "attributes", None))
        return (
            trace_id,
            span_id,
            parent_id,
            span.name,
            self._service_name,
            status,
            start_ns,
            round(duration_ms, 3),
            json.dumps(attrs),
        )

    def _ensure_conn(self):
        import psycopg

        if self._conn is not None and not self._conn.closed:
            return self._conn
        self._conn = psycopg.connect(self._dsn, autocommit=True, connect_timeout=3)
        return self._conn

    def _drain_to_db(self, max_batch: int = 256) -> None:
        rows: list[tuple] = []
        while len(rows) < max_batch:
            try:
                rows.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not rows:
            return
        with self._lock:
            try:
                conn = self._ensure_conn()
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO otel_spans (
                            trace_id, span_id, parent_span_id, name,
                            service, status, start_time_ns, duration_ms, attributes
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                        """,
                        rows,
                    )
            except Exception as exc:
                log.debug("otel_spans batch write failed (dropped %d): %s", len(rows), type(exc).__name__)
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None

    def export(self, spans):
        for span in spans:
            self._enqueue(self._span_to_row(span))
        self._drain_to_db()
        return _SpanExportResult.SUCCESS

    def force_flush(self, timeout_millis: int = 5000) -> bool:
        while not self._queue.empty():
            self._drain_to_db()
        return True

    def shutdown(self) -> None:
        try:
            self.force_flush()
        finally:
            with self._lock:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None


_provider = None
_exporter_mode = "none"


class _NoiseFilterSpanProcessor(_SpanProcessor if _OTEL_AVAILABLE else object):
    """Suppress /health and /health/ready root spans and all of their child spans."""

    def __init__(self, downstream: Any, max_dropped_traces: int = 512):
        self._downstream = downstream
        self._lock = threading.Lock()
        self._ring: deque[int] = deque()
        self._dropped: set[int] = set()
        self._max = max_dropped_traces

    def _is_health_span(self, span: Any) -> bool:
        name = getattr(span, "name", "") or ""
        if name in _IGNORED_SPAN_NAMES:
            return True
        attrs = getattr(span, "attributes", None) or {}
        for key in ("http.route", "url.path", "http.target"):
            val = attrs.get(key)
            if isinstance(val, str):
                path = val.split("?", 1)[0]
                if path in _IGNORED_HTTP_PATHS:
                    return True
        return False

    def _mark_dropped(self, trace_id: int) -> None:
        if not trace_id:
            return
        with self._lock:
            if trace_id in self._dropped:
                return
            self._dropped.add(trace_id)
            self._ring.append(trace_id)
            while len(self._ring) > self._max:
                old = self._ring.popleft()
                self._dropped.discard(old)

    def _is_dropped_trace(self, trace_id: int) -> bool:
        with self._lock:
            return trace_id in self._dropped

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        ctx = span.get_span_context() if hasattr(span, "get_span_context") else None
        tid = getattr(ctx, "trace_id", 0)
        if self._is_health_span(span):
            self._mark_dropped(tid)
            return
        if tid and self._is_dropped_trace(tid):
            return
        if hasattr(self._downstream, "on_start"):
            self._downstream.on_start(span, parent_context)

    def on_end(self, span: Any) -> None:
        ctx = span.get_span_context() if hasattr(span, "get_span_context") else None
        tid = getattr(ctx, "trace_id", 0)
        if self._is_health_span(span):
            self._mark_dropped(tid)
            return
        if tid and self._is_dropped_trace(tid):
            return
        self._downstream.on_end(span)

    def shutdown(self) -> None:
        self._downstream.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._downstream.force_flush(timeout_millis)


def init_observability(settings, service_name: str | None = None) -> str:
    """Configure OTel TracerProvider once based on settings.obs_exporter."""
    global _provider, _exporter_mode
    mode = (getattr(settings, "obs_exporter", "none") or "none").strip().lower()
    if mode == "none" or not _OTEL_AVAILABLE:
        _exporter_mode = "none"
        return _exporter_mode

    svc_name = service_name or getattr(settings, "otel_service_name", "agent-hub")
    resource = _OtelResource.create({"service.name": svc_name})
    provider = _TracerProvider(resource=resource)

    if mode == "postgres":
        dsn = getattr(settings, "postgres_dsn", "")
        if not dsn:
            log.warning("OBS_EXPORTER=postgres requested without POSTGRES_DSN; tracing disabled")
            _exporter_mode = "none"
            return _exporter_mode
        exporter = PostgresSpanExporter(dsn=dsn, service_name=svc_name)
        batch = _BatchSpanProcessor(exporter, max_queue_size=1024, max_export_batch_size=128, schedule_delay_millis=2000)
        provider.add_span_processor(_NoiseFilterSpanProcessor(batch))
        _exporter_mode = "postgres"
    elif mode == "langsmith":
        api_key = getattr(settings, "langsmith_api_key", "")
        if not api_key:
            log.warning("OBS_EXPORTER=langsmith requested without LANGSMITH_API_KEY; tracing disabled")
            _exporter_mode = "none"
            return _exporter_mode
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:
            log.warning("opentelemetry-exporter-otlp-proto-http not installed; tracing disabled")
            _exporter_mode = "none"
            return _exporter_mode
        project = getattr(settings, "langsmith_project", "agent-hub")
        exporter = OTLPSpanExporter(
            endpoint="https://api.smith.langchain.com/otel/v1/traces",
            headers={"x-api-key": api_key, "Langsmith-Project": project},
        )
        provider.add_span_processor(_NoiseFilterSpanProcessor(_BatchSpanProcessor(exporter)))
        _exporter_mode = "langsmith"
    else:
        log.warning("Unknown OBS_EXPORTER=%r; tracing disabled", mode)
        _exporter_mode = "none"
        return _exporter_mode

    _otel_trace.set_tracer_provider(provider)
    _provider = provider
    log.info("Observability initialized (exporter=%s, service=%s)", _exporter_mode, svc_name)
    return _exporter_mode


def flush_observability(timeout_millis: int = 5000) -> None:
    if _provider is not None:
        try:
            _provider.force_flush(timeout_millis=timeout_millis)
        except Exception:
            pass


def shutdown_observability() -> None:
    global _provider, _exporter_mode
    if _provider is not None:
        try:
            _provider.shutdown()
        except Exception:
            pass
        _provider = None
    _exporter_mode = "none"


def current_trace_id() -> str | None:
    """Return active W3C 32-hex trace_id, or None if no recording span is active."""
    if not _OTEL_AVAILABLE:
        return None
    span = _otel_trace.get_current_span()
    if span is None:
        return None
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None
    return f"{ctx.trace_id:032x}"


@contextmanager
def start_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    """Start a redacted OTel span (safe no-op when observability is disabled)."""
    if not _OTEL_AVAILABLE or _provider is None:
        yield _NoOpSpan()
        return
    tracer = _otel_trace.get_tracer("agent-hub")
    with tracer.start_as_current_span(name) as span:
        for k, v in redact_dict(attributes).items():
            if isinstance(v, (dict, list)):
                span.set_attribute(k, json.dumps(v))
            elif v is not None:
                span.set_attribute(k, v)
        try:
            yield span
        except BaseException as exc:
            span.record_exception(exc)
            span.set_status(_Status(_StatusCode.ERROR, type(exc).__name__))
            raise


@contextmanager
def start_detached_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    """Start a redacted OTel span without mutating ContextVar (safe inside async generators)."""
    if not _OTEL_AVAILABLE or _provider is None:
        yield _NoOpSpan()
        return
    tracer = _otel_trace.get_tracer("agent-hub")
    span = tracer.start_span(name)
    for k, v in redact_dict(attributes).items():
        if isinstance(v, (dict, list)):
            span.set_attribute(k, json.dumps(v))
        elif v is not None:
            span.set_attribute(k, v)
    try:
        yield span
    except GeneratorExit:
        span.set_attribute("cancelled_by_consumer", True)
        raise
    except BaseException as exc:
        span.record_exception(exc)
        span.set_status(_Status(_StatusCode.ERROR, type(exc).__name__))
        raise
    finally:
        span.end()
