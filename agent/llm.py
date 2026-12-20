"""Role-aware LLM router over freellmapi's OpenAI-compatible endpoint.

Adds role-scoped X-Session-Id affinity, SSE streaming (cancellation-safe for barge-in),
bounded retries honoring Retry-After, tier fallback, and rich OTel telemetry.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

from .observability import start_detached_span, start_span

RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
VOICE_ROLES = frozenset({"voice_concierge", "voice", "dispatch", "router"})


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    message: dict[str, Any]
    model_requested: str
    routed_via: str = ""
    strategy: str = ""
    gateway_request_id: str = ""
    compressed: str = ""
    ttfb_ms: int = 0
    duration_ms: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0
    fallback_tier: int = 0


def _dedupe_chain(models: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for m in models:
        m = (m or "").strip()
        if m and m not in seen:
            seen.add(m)
            out.append(m)
    return tuple(out) or ("auto:balanced",)


def _parse_retry_after(header_value: str | None, cap_sec: float) -> float | None:
    if not header_value:
        return None
    try:
        delay = float(header_value.strip())
    except ValueError:
        return None
    return max(0.0, min(delay, cap_sec))


class LLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        model_fast: str = "auto:fast",
        model_smart: str = "auto:smart",
        model_code: str = "auto:smart",
        model_review: str = "auto:smart",
        model_reliable: str = "auto:reliable",
        timeout: float = 120.0,
        voice_timeout: float = 8.0,
        retries_per_tier: int = 1,
        backoff_base_sec: float = 0.5,
    ):
        self.model = model
        self.model_fast = model_fast
        self.model_smart = model_smart
        self.model_code = model_code
        self.model_review = model_review
        self.model_reliable = model_reliable
        self._default_timeout = timeout
        self._voice_timeout = httpx.Timeout(connect=3.0, read=voice_timeout, write=5.0, pool=3.0)
        self._retries_per_tier = max(0, retries_per_tier)
        self._backoff_base = max(0.0, backoff_base_sec)
        self._has_key = bool(api_key.strip())
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key.strip()}"} if self._has_key else {},
            timeout=timeout,
        )

    async def close(self) -> None:
        await self._http.aclose()

    def fallback_chain_for(self, role: str, model_override: str | None = None) -> tuple[str, ...]:
        if model_override:
            return _dedupe_chain([model_override, self.model_reliable, "auto:balanced"])
        role_key = (role or "default").strip().lower()
        if role_key in ("voice_concierge", "voice", "dispatch", "router"):
            return _dedupe_chain([self.model_fast, "auto:balanced", self.model_reliable])
        if role_key in ("coder", "engineer"):
            return _dedupe_chain([self.model_code, self.model_reliable, "auto:balanced"])
        if role_key in ("qa_reviewer", "reviewer", "qa"):
            return _dedupe_chain([self.model_review, self.model_reliable, "auto:balanced"])
        if role_key in ("summarizer", "memory"):
            return _dedupe_chain([self.model_reliable, "auto:balanced"])
        if role_key in ("architect", "pm_supervisor", "planner"):
            return _dedupe_chain([self.model_smart, self.model_reliable, "auto:balanced"])
        return _dedupe_chain([self.model, self.model_reliable, "auto:balanced"])

    @staticmethod
    def _is_voice_role(role: str) -> bool:
        return (role or "").strip().lower() in VOICE_ROLES

    def _cap_for_role(self, role: str) -> float:
        return 4.0 if self._is_voice_role(role) else 12.0

    def _timeout_for_role(self, role: str) -> float | httpx.Timeout:
        return self._voice_timeout if self._is_voice_role(role) else self._default_timeout

    def _headers(self, session_id: str, role: str) -> dict[str, str]:
        scoped = f"{session_id}:{role}" if role else session_id
        return {
            "X-Session-Id": scoped,       # role-scoped affinity preserves fast/smart routing
            "X-FreeLLM-Cache": "off",     # never replay a cached action
        }

    def _backoff_delay(self, attempt: int, retry_after: str | None, cap_sec: float) -> float:
        parsed = _parse_retry_after(retry_after, cap_sec)
        if parsed is not None:
            return parsed
        jitter = random.uniform(0.0, 0.25 * self._backoff_base) if self._backoff_base > 0 else 0.0
        return min(cap_sec, (self._backoff_base * (2 ** attempt)) + jitter)

    @staticmethod
    def _extract_gateway_meta(headers: httpx.Headers) -> dict[str, str]:
        return {
            "routed_via": headers.get("x-routed-via", ""),
            "strategy": headers.get("x-freellm-routing-strategy", ""),
            "gateway_request_id": headers.get("x-request-id", ""),
            "compressed": headers.get("x-freellm-compress", ""),
        }

    @staticmethod
    def _attach_span_metrics(span: Any, role: str, result: LLMResult) -> None:
        span.set_attribute("llm.role", role)
        span.set_attribute("llm.model_requested", result.model_requested)
        if result.routed_via:
            span.set_attribute("llm.routed_via", result.routed_via)
        if result.strategy:
            span.set_attribute("llm.strategy", result.strategy)
        if result.gateway_request_id:
            span.set_attribute("llm.gateway_request_id", result.gateway_request_id)
        if result.compressed:
            span.set_attribute("llm.compressed", result.compressed)
        span.set_attribute("llm.ttfb_ms", result.ttfb_ms)
        span.set_attribute("llm.duration_ms", result.duration_ms)
        span.set_attribute("llm.retry_count", result.retry_count)
        span.set_attribute("llm.fallback_tier", result.fallback_tier)
        if result.usage:
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if k in result.usage and result.usage[k] is not None:
                    span.set_attribute(f"llm.{k}", int(result.usage[k]))

    async def chat_routed(
        self,
        messages: list[dict],
        tools: list[dict],
        session_id: str,
        *,
        role: str = "default",
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResult:
        if not self._has_key:
            raise LLMError("FREELLM_API_KEY is empty. Add your freellmapi unified key to .env.")
        chain = self.fallback_chain_for(role, model_override=model)
        headers = self._headers(session_id, role)
        cap_sec = self._cap_for_role(role)
        req_timeout = self._timeout_for_role(role)
        is_voice = self._is_voice_role(role)
        total_retries = 0
        last_error = "unknown error"

        with start_span(
            "freellmapi.chat",
            {
                "llm.role": role,
                "llm.model_requested": chain[0],
                "llm.tools_count": len(tools),
                "session.id": f"{session_id}:{role}" if role else session_id,
            },
        ) as span:
            for tier_idx, chosen_model in enumerate(chain):
                body: dict[str, Any] = {
                    "model": chosen_model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    body["max_tokens"] = max_tokens
                if tools:
                    body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)

                for attempt in range(self._retries_per_tier + 1):
                    t0 = time.monotonic()
                    try:
                        response = await self._http.post(
                            "chat/completions",
                            json=body,
                            headers=headers,
                            timeout=req_timeout,
                        )
                    except httpx.TimeoutException as exc:
                        last_error = f"freellmapi timed out ({type(exc).__name__})"
                        if not is_voice and attempt < self._retries_per_tier:
                            total_retries += 1
                            await asyncio.sleep(self._backoff_delay(attempt, None, cap_sec))
                            continue
                        break
                    except httpx.HTTPError as exc:
                        last_error = f"Cannot reach freellmapi ({type(exc).__name__})"
                        if attempt < self._retries_per_tier:
                            total_retries += 1
                            await asyncio.sleep(self._backoff_delay(attempt, None, cap_sec))
                            continue
                        break

                    span.set_attribute("http.status_code", response.status_code)
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        last_error = f"freellmapi returned {response.status_code}: {response.text[:240]}"
                        if attempt < self._retries_per_tier:
                            total_retries += 1
                            delay = self._backoff_delay(attempt, response.headers.get("retry-after"), cap_sec)
                            await asyncio.sleep(delay)
                            continue
                        break

                    if response.status_code == 404:
                        last_error = f"freellmapi model not found (404): {chosen_model}"
                        break

                    if response.status_code >= 400:
                        raise LLMError(f"freellmapi returned {response.status_code}: {response.text[:300]}")

                    try:
                        payload = response.json()
                        message = payload["choices"][0]["message"]
                    except (ValueError, KeyError, IndexError, TypeError):
                        last_error = "freellmapi sent a response without a message"
                        if attempt < self._retries_per_tier:
                            total_retries += 1
                            await asyncio.sleep(self._backoff_delay(attempt, None, cap_sec))
                            continue
                        break

                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    meta = self._extract_gateway_meta(response.headers)
                    result = LLMResult(
                        message=message,
                        model_requested=chosen_model,
                        routed_via=meta["routed_via"],
                        strategy=meta["strategy"],
                        gateway_request_id=meta["gateway_request_id"],
                        compressed=meta["compressed"],
                        ttfb_ms=elapsed_ms,
                        duration_ms=elapsed_ms,
                        usage=payload.get("usage") or {},
                        retry_count=total_retries,
                        fallback_tier=tier_idx,
                    )
                    self._attach_span_metrics(span, role, result)
                    return result

            span.set_attribute("llm.retry_count", total_retries)
            raise LLMError(f"All LLM fallback tiers failed ({' -> '.join(chain)}): {last_error}")

    async def chat(self, messages: list[dict], tools: list[dict], session_id: str, *, role: str = "default") -> dict:
        """Backwards-compatible wrapper returning the OpenAI assistant message dict."""
        result = await self.chat_routed(messages, tools, session_id, role=role)
        return result.message

    async def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict],
        session_id: str,
        *,
        role: str = "voice_concierge",
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE completion deltas, accumulate tool calls, and emit final LLMResult.

        Yields:
          {"type": "delta", "text": "..."}
          {"type": "done", "result": LLMResult}
        """
        if not self._has_key:
            raise LLMError("FREELLM_API_KEY is empty. Add your freellmapi unified key to .env.")
        chain = self.fallback_chain_for(role, model_override=model)
        headers = self._headers(session_id, role)
        cap_sec = self._cap_for_role(role)
        req_timeout = self._timeout_for_role(role)
        is_voice = self._is_voice_role(role)
        total_retries = 0
        last_error = "unknown error"

        with start_detached_span(
            "freellmapi.chat",
            {
                "llm.role": role,
                "llm.stream": True,
                "llm.model_requested": chain[0],
                "llm.tools_count": len(tools),
                "session.id": f"{session_id}:{role}" if role else session_id,
            },
        ) as span:
            for tier_idx, chosen_model in enumerate(chain):
                body: dict[str, Any] = {
                    "model": chosen_model,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if max_tokens is not None:
                    body["max_tokens"] = max_tokens
                if tools:
                    body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)

                for attempt in range(self._retries_per_tier + 1):
                    t0 = time.monotonic()
                    ttfb_ms = 0
                    text_parts: list[str] = []
                    tool_calls_acc: dict[int, dict[str, Any]] = {}
                    usage: dict[str, Any] = {}
                    emitted_any = False

                    try:
                        async with self._http.stream(
                            "POST",
                            "chat/completions",
                            json=body,
                            headers=headers,
                            timeout=req_timeout,
                        ) as resp:
                            span.set_attribute("http.status_code", resp.status_code)
                            if resp.status_code in RETRYABLE_STATUS_CODES:
                                err_body = (await resp.aread()).decode("utf-8", "replace")[:240]
                                last_error = f"freellmapi returned {resp.status_code}: {err_body}"
                                if attempt < self._retries_per_tier:
                                    total_retries += 1
                                    delay = self._backoff_delay(attempt, resp.headers.get("retry-after"), cap_sec)
                                    await asyncio.sleep(delay)
                                    continue
                                break
                            if resp.status_code == 404:
                                last_error = f"freellmapi model not found (404): {chosen_model}"
                                break
                            if resp.status_code >= 400:
                                err_body = (await resp.aread()).decode("utf-8", "replace")[:300]
                                raise LLMError(f"freellmapi returned {resp.status_code}: {err_body}")

                            meta = self._extract_gateway_meta(resp.headers)
                            async for line in resp.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                except ValueError:
                                    continue
                                if chunk.get("usage"):
                                    usage = chunk["usage"]
                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                content_delta = delta.get("content")
                                if content_delta:
                                    if not emitted_any:
                                        ttfb_ms = int((time.monotonic() - t0) * 1000)
                                        emitted_any = True
                                    text_parts.append(content_delta)
                                    yield {"type": "delta", "text": content_delta}
                                for tc in delta.get("tool_calls") or []:
                                    idx = int(tc.get("index", 0))
                                    slot = tool_calls_acc.setdefault(
                                        idx,
                                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                                    )
                                    if tc.get("id"):
                                        slot["id"] = tc["id"]
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        slot["function"]["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        slot["function"]["arguments"] += fn["arguments"]
                    except asyncio.CancelledError:
                        span.set_attribute("llm.cancelled", True)
                        span.set_attribute("llm.duration_ms", int((time.monotonic() - t0) * 1000))
                        raise
                    except httpx.TimeoutException as exc:
                        last_error = f"freellmapi timed out ({type(exc).__name__})"
                        if emitted_any:
                            raise LLMError(f"Stream interrupted mid-response: {last_error}") from exc
                        if not is_voice and attempt < self._retries_per_tier:
                            total_retries += 1
                            await asyncio.sleep(self._backoff_delay(attempt, None, cap_sec))
                            continue
                        break
                    except httpx.HTTPError as exc:
                        last_error = f"Cannot reach freellmapi ({type(exc).__name__})"
                        if not emitted_any and attempt < self._retries_per_tier:
                            total_retries += 1
                            await asyncio.sleep(self._backoff_delay(attempt, None, cap_sec))
                            continue
                        if emitted_any:
                            raise LLMError(f"Stream interrupted mid-response: {last_error}") from exc
                        break

                    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
                    if tool_calls_acc:
                        message["tool_calls"] = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    result = LLMResult(
                        message=message,
                        model_requested=chosen_model,
                        routed_via=meta["routed_via"],
                        strategy=meta["strategy"],
                        gateway_request_id=meta["gateway_request_id"],
                        compressed=meta["compressed"],
                        ttfb_ms=ttfb_ms or elapsed_ms,
                        duration_ms=elapsed_ms,
                        usage=usage,
                        retry_count=total_retries,
                        fallback_tier=tier_idx,
                    )
                    self._attach_span_metrics(span, role, result)
                    yield {"type": "done", "result": result}
                    return

            raise LLMError(f"All streaming LLM fallback tiers failed ({' -> '.join(chain)}): {last_error}")
