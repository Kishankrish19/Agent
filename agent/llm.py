"""The brain: freellmapi's OpenAI-compatible chat endpoint."""
import time

import httpx

from .observability import start_span


class LLMError(Exception):
    pass


class LLM:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.model = model
        self._has_key = bool(api_key.strip())
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key.strip()}"} if self._has_key else {},
            timeout=120,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def chat(self, messages: list[dict], tools: list[dict], session_id: str) -> dict:
        if not self._has_key:
            raise LLMError("FREELLM_API_KEY is empty. Add your freellmapi unified key to .env.")
        body = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        t0 = time.monotonic()
        with start_span(
            "freellmapi.chat",
            {"llm.model": self.model, "llm.tools_count": len(tools), "session.id": session_id},
        ) as span:
            try:
                response = await self._http.post(
                    "chat/completions",
                    json=body,
                    headers={
                        "X-Session-Id": session_id,  # keeps one chat on one model
                        "X-FreeLLM-Cache": "off",    # never replay a cached action
                    },
                )
            except httpx.HTTPError as exc:
                span.set_attribute("llm.duration_ms", int((time.monotonic() - t0) * 1000))
                raise LLMError(f"Cannot reach freellmapi ({type(exc).__name__}). Is it running?") from exc
            span.set_attribute("http.status_code", response.status_code)
            span.set_attribute("llm.duration_ms", int((time.monotonic() - t0) * 1000))
            if response.status_code >= 400:
                raise LLMError(f"freellmapi returned {response.status_code}: {response.text[:300]}")
            try:
                return response.json()["choices"][0]["message"]
            except (ValueError, KeyError, IndexError) as exc:
                raise LLMError("freellmapi sent a response without a message") from exc
