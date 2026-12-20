"""MCP client side: keeps one connection per app and exposes their tools to the model."""
import asyncio
import fnmatch
import logging
import os
import time

from mcp import Client, StdioServerParameters

from .config import ROOT, AppConfig
from .observability import start_span

log = logging.getLogger("agent.hub")

# Credentials travel in the MCP request's _meta, never in tool arguments,
# so they are invisible to the model.
CREDENTIALS_META_KEY = "agenthub/credentials"
TOOL_TIMEOUT_SECONDS = 60
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy")


def simplify_schema(node):
    """Make a JSON schema easy for any model or provider: no anyOf/null unions, no titles.

    Only the copy sent to the model is simplified. The MCP server still validates the real schema.
    """
    if isinstance(node, list):
        return [simplify_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    node = {k: v for k, v in node.items() if k != "title" and not (k == "default" and v is None)}
    options = node.pop("anyOf", None)
    if options:
        options = [o for o in options if o.get("type") != "null"]
        if len(options) == 1:
            node = {**simplify_schema(options[0]), **node}
        else:  # a mix such as string | integer | number: plain text covers all of them
            node.setdefault("type", "string")
    return {k: simplify_schema(v) if k in ("properties", "items") or isinstance(v, (dict, list)) else v
            for k, v in node.items()}


class AppConnection:
    def __init__(self, config: AppConfig):
        self.config = config
        self.tools: dict = {}  # tool name -> mcp Tool
        self._client: Client | None = None
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._start_lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._client is not None

    def _target(self):
        if self.config.url:
            return self.config.url
        # MCP servers only get a small safe set of variables, so pass proxy settings on explicitly.
        proxies = {k: os.environ[k] for k in PROXY_VARS if k in os.environ}
        return StdioServerParameters(
            command=self.config.command,
            args=self.config.args,
            env={**proxies, **self.config.env},
            cwd=str(ROOT),
        )

    async def start(self) -> None:
        async with self._start_lock:
            if self._client:
                return
            await self.stop()
            self._stop = asyncio.Event()
            ready = asyncio.Event()
            self._task = asyncio.create_task(self._run(ready, self._stop))
            await asyncio.wait_for(ready.wait(), timeout=30)
            if not self._client:
                raise ConnectionError(f"Could not start the MCP server for '{self.config.name}'")

    async def _run(self, ready: asyncio.Event, stop: asyncio.Event) -> None:
        # One task owns the connection from open to close (required by anyio).
        try:
            async with Client(self._target()) as client:
                listed = await client.list_tools()
                self.tools = {t.name: t for t in listed.tools}
                self._client = client
                ready.set()
                await stop.wait()
        except Exception:
            log.exception("MCP connection for '%s' failed", self.config.name)
        finally:
            self._client = None
            ready.set()

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def needs_confirmation(self, tool_name: str) -> bool:
        annotations = self.tools[tool_name].annotations
        if annotations and annotations.destructive_hint:
            return True
        return any(fnmatch.fnmatch(tool_name, pattern) for pattern in self.config.confirm)

    async def call(self, tool_name: str, arguments: dict, credentials: dict | None) -> tuple[bool, str]:
        """Run a tool. Returns (is_error, text)."""
        t0 = time.monotonic()
        with start_span(
            "mcp.tool_call",
            {"mcp.app": self.config.name, "mcp.tool": tool_name, "mcp.args": arguments},
        ) as span:
            try:
                await self.start()
                meta = {CREDENTIALS_META_KEY: credentials} if credentials else None
                result = await self._client.call_tool(
                    tool_name, arguments, read_timeout_seconds=TOOL_TIMEOUT_SECONDS, meta=meta
                )
            except Exception as exc:
                span.set_attribute("mcp.ok", False)
                span.set_attribute("mcp.duration_ms", int((time.monotonic() - t0) * 1000))
                log.exception("Tool %s.%s failed", self.config.name, tool_name)
                await self.stop()  # reconnect next time
                # Deliberately no automatic retry: the action may already have happened.
                return True, f"The tool call failed and its outcome is unknown: {type(exc).__name__}"
            text = "\n".join(block.text for block in result.content if block.type == "text")
            is_error = bool(result.is_error)
            span.set_attribute("mcp.ok", not is_error)
            span.set_attribute("mcp.duration_ms", int((time.monotonic() - t0) * 1000))
            return is_error, text


class ToolHub:
    def __init__(self, apps: dict[str, AppConfig]):
        self.apps = {name: AppConnection(cfg) for name, cfg in apps.items()}

    async def start(self) -> None:
        for name, conn in self.apps.items():
            try:
                await conn.start()
                log.info("Connected '%s' with %d tools", name, len(conn.tools))
            except Exception as exc:  # one broken app must not take the others down
                log.error("App '%s' is unavailable: %s", name, exc)

    async def stop(self) -> None:
        for conn in self.apps.values():
            await conn.stop()

    @staticmethod
    def full_name(app: str, tool: str) -> str:
        return f"{app}__{tool}"[:64]

    def tool_count(self) -> int:
        return sum(len(c.tools) for c in self.apps.values())

    def openai_tools(self, app_names) -> list[dict]:
        out = []
        for app in app_names:
            conn = self.apps.get(app)
            for tool in (conn.tools.values() if conn else []):
                out.append({
                    "type": "function",
                    "function": {
                        "name": self.full_name(app, tool.name),
                        "description": f"[{app}] {tool.description or ''}".strip(),
                        "parameters": simplify_schema(tool.input_schema),
                    },
                })
        return out

    def resolve(self, full_name: str) -> tuple[AppConnection, str] | None:
        for app, conn in self.apps.items():
            for tool in conn.tools:
                if self.full_name(app, tool) == full_name:
                    return conn, tool
        return None
