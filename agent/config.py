import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    api_keys: dict[str, str]  # api key -> user id
    vault_key: str
    db_path: Path
    apps_file: Path
    cors_origins: list[str]
    storage_backend: str = "sqlite"
    postgres_dsn: str = ""
    redis_url: str = ""
    obs_exporter: str = "none"
    otel_service_name: str = "agent-hub"
    otel_retention_days: int = 14
    langsmith_api_key: str = ""
    langsmith_project: str = "agent-hub"
    # Phase C: role routing, memory budgets, orchestrator
    orchestrator_engine: str = "legacy"  # legacy | langgraph
    llm_model_fast: str = "auto:fast"
    llm_model_smart: str = "auto:smart"
    llm_model_code: str = "auto:smart"
    llm_model_review: str = "auto:smart"
    llm_model_reliable: str = "auto:reliable"
    workspaces_root: Path = field(default_factory=lambda: ROOT / "workspaces")
    context_budget_voice: int = 2200
    context_budget_work: int = 5500
    history_budget_voice: int = 2000
    history_budget_work: int = 6500
    max_graph_steps: int = 40
    max_qa_bounces: int = 2
    max_ceo_bounces: int = 1
    max_escalation_rounds: int = 2
    max_task_llm_calls: int = 60
    task_timeout_sec: int = 900
    orchestrator_poll_sec: float = 1.0
    # Phase F: Hybrid RAG (pgvector + fastembed), Preview Hosting & GitHub IT workflow
    embeddings_enabled: bool = True
    embeddings_model: str = "BAAI/bge-small-en-v1.5"
    embeddings_cache_dir: Path = field(default_factory=lambda: ROOT / "data" / "embeddings")
    preview_port_min: int = 18000
    preview_port_max: int = 18099
    max_active_previews: int = 5
    preview_ttl_hours: int = 72
    github_default_private: bool = True
    github_repo_prefix: str = "ai-"
    # Phase D: LiveKit WebRTC, TURN & Piper TTS
    livekit_url: str = "http://127.0.0.1:7880"
    livekit_public_url: str = "wss://rtc-agent.flicks.dpdns.org"
    livekit_api_key: str = ""
    livekit_api_secret: str = ""
    turn_domain: str = "turn-agent.flicks.dpdns.org"
    piper_voice_model: Path = field(default_factory=lambda: ROOT / "data" / "voices" / "en_US-lessac-medium.onnx")
    piper_voice_config: Path = field(default_factory=lambda: ROOT / "data" / "voices" / "en_US-lessac-medium.onnx.json")
    # Phase E: Android FCM wake-ring & autonomous callbacks
    api_public_base_url: str = "https://api-agent.flicks.dpdns.org"
    fcm_enabled: bool = False
    fcm_project_id: str = ""
    fcm_service_account_file: Path = field(default_factory=lambda: ROOT / "data" / "fcm-service-account.json")
    max_callbacks_per_hour: int = 6
    callback_dedupe_sec: int = 300
    call_ring_timeout_sec: int = 45
    quiet_hours_utc: str = ""
    max_llm_calls: int = 12      # per user message / worker micro-loop
    max_direct_tools: int = 25   # above this, tools are loaded app by app


@dataclass
class AppConfig:
    name: str
    description: str
    instructions: str = ""
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    auth_fields: list[dict] = field(default_factory=list)
    auth_help: str = ""
    auth_tools: list[str] = field(default_factory=list)  # empty = all tools require auth
    confirm: list[str] = field(default_factory=list)


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def load_settings() -> Settings:
    keys = {}
    for pair in _csv(os.environ.get("AGENT_API_KEYS", "")):
        key, _, user = pair.partition(":")
        keys[key] = user or "me"
    if not keys or not os.environ.get("VAULT_KEY"):
        raise RuntimeError("AGENT_API_KEYS / VAULT_KEY missing. Run: python init_env.py")
    storage_backend = os.environ.get("STORAGE_BACKEND", "sqlite").strip().lower()
    if storage_backend not in ("sqlite", "postgres"):
        raise RuntimeError(f"Unsupported STORAGE_BACKEND={storage_backend!r}; use 'sqlite' or 'postgres'")
    postgres_dsn = os.environ.get("POSTGRES_DSN", "").strip()
    if storage_backend == "postgres" and not postgres_dsn:
        raise RuntimeError("STORAGE_BACKEND=postgres requires POSTGRES_DSN in .env")
    engine = os.environ.get("ORCHESTRATOR_ENGINE", "legacy").strip().lower()
    if engine not in ("legacy", "langgraph"):
        raise RuntimeError(f"Unsupported ORCHESTRATOR_ENGINE={engine!r}; use 'legacy' or 'langgraph'")
    ws_raw = os.environ.get("WORKSPACES_ROOT", "").strip()
    workspaces_root = Path(ws_raw) if ws_raw else (ROOT / "workspaces")
    if not workspaces_root.is_absolute():
        workspaces_root = (ROOT / workspaces_root).resolve()

    def _rel_path(env_key: str, default_rel: str) -> Path:
        raw = os.environ.get(env_key, "").strip()
        p = Path(raw) if raw else (ROOT / default_rel)
        return p if p.is_absolute() else (ROOT / p).resolve()

    return Settings(
        llm_base_url=os.environ.get("FREELLM_BASE_URL", "http://127.0.0.1:5555/v1"),
        llm_api_key=os.environ.get("FREELLM_API_KEY", ""),
        llm_model=os.environ.get("FREELLM_MODEL", "auto:smart"),
        api_keys=keys,
        vault_key=os.environ["VAULT_KEY"],
        db_path=Path(os.environ.get("DB_PATH", ROOT / "data" / "agent.db")),
        apps_file=Path(os.environ.get("APPS_FILE", ROOT / "apps.yaml")),
        cors_origins=_csv(os.environ.get("CORS_ORIGINS", "")),
        storage_backend=storage_backend,
        postgres_dsn=postgres_dsn,
        redis_url=os.environ.get("REDIS_URL", "").strip(),
        obs_exporter=os.environ.get("OBS_EXPORTER", "none").strip().lower(),
        otel_service_name=os.environ.get("OTEL_SERVICE_NAME", "agent-hub").strip(),
        otel_retention_days=int(os.environ.get("OTEL_RETENTION_DAYS", "14")),
        langsmith_api_key=os.environ.get("LANGSMITH_API_KEY", "").strip(),
        langsmith_project=os.environ.get("LANGSMITH_PROJECT", "agent-hub").strip(),
        orchestrator_engine=engine,
        llm_model_fast=os.environ.get("FREELLM_MODEL_FAST", "auto:fast").strip(),
        llm_model_smart=os.environ.get("FREELLM_MODEL_SMART", "auto:smart").strip(),
        llm_model_code=os.environ.get("FREELLM_MODEL_CODE", "auto:smart").strip(),
        llm_model_review=os.environ.get("FREELLM_MODEL_REVIEW", "auto:smart").strip(),
        llm_model_reliable=os.environ.get("FREELLM_MODEL_RELIABLE", "auto:reliable").strip(),
        workspaces_root=workspaces_root,
        context_budget_voice=int(os.environ.get("CONTEXT_BUDGET_VOICE", "2200")),
        context_budget_work=int(os.environ.get("CONTEXT_BUDGET_WORK", "5500")),
        history_budget_voice=int(os.environ.get("HISTORY_BUDGET_VOICE", "2000")),
        history_budget_work=int(os.environ.get("HISTORY_BUDGET_WORK", "6500")),
        max_graph_steps=int(os.environ.get("MAX_GRAPH_STEPS", "40")),
        max_qa_bounces=int(os.environ.get("MAX_QA_BOUNCES", "2")),
        max_ceo_bounces=int(os.environ.get("MAX_CEO_BOUNCES", "1")),
        max_escalation_rounds=int(os.environ.get("MAX_ESCALATION_ROUNDS", "2")),
        max_task_llm_calls=int(os.environ.get("MAX_TASK_LLM_CALLS", "60")),
        task_timeout_sec=int(os.environ.get("TASK_TIMEOUT_SEC", "900")),
        orchestrator_poll_sec=float(os.environ.get("ORCHESTRATOR_POLL_SEC", "1.0")),
        embeddings_enabled=os.environ.get("EMBEDDINGS_ENABLED", "true").strip().lower() == "true",
        embeddings_model=os.environ.get("EMBEDDINGS_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        embeddings_cache_dir=_rel_path("EMBEDDINGS_CACHE_DIR", "data/embeddings"),
        preview_port_min=int(os.environ.get("PREVIEW_PORT_MIN", "18000")),
        preview_port_max=int(os.environ.get("PREVIEW_PORT_MAX", "18099")),
        max_active_previews=int(os.environ.get("MAX_ACTIVE_PREVIEWS", "5")),
        preview_ttl_hours=int(os.environ.get("PREVIEW_TTL_HOURS", "72")),
        github_default_private=os.environ.get("GITHUB_DEFAULT_PRIVATE", "true").strip().lower() == "true",
        github_repo_prefix=os.environ.get("GITHUB_REPO_PREFIX", "ai-").strip(),
        livekit_url=os.environ.get("LIVEKIT_URL", "http://127.0.0.1:7880").strip(),
        livekit_public_url=os.environ.get("LIVEKIT_PUBLIC_URL", "wss://rtc-agent.flicks.dpdns.org").strip(),
        livekit_api_key=os.environ.get("LIVEKIT_API_KEY", "").strip(),
        livekit_api_secret=os.environ.get("LIVEKIT_API_SECRET", "").strip(),
        turn_domain=os.environ.get("TURN_DOMAIN", "turn-agent.flicks.dpdns.org").strip(),
        piper_voice_model=_rel_path("PIPER_VOICE_MODEL", "data/voices/en_US-lessac-medium.onnx"),
        piper_voice_config=_rel_path("PIPER_VOICE_CONFIG", "data/voices/en_US-lessac-medium.onnx.json"),
        api_public_base_url=os.environ.get("API_PUBLIC_BASE_URL", "https://api-agent.flicks.dpdns.org").strip().rstrip("/"),
        fcm_enabled=os.environ.get("FCM_ENABLED", "false").strip().lower() == "true",
        fcm_project_id=os.environ.get("FCM_PROJECT_ID", "").strip(),
        fcm_service_account_file=_rel_path("FCM_SERVICE_ACCOUNT_FILE", "data/fcm-service-account.json"),
        max_callbacks_per_hour=int(os.environ.get("MAX_CALLBACKS_PER_HOUR", "6")),
        callback_dedupe_sec=int(os.environ.get("CALLBACK_DEDUPE_SEC", "300")),
        call_ring_timeout_sec=int(os.environ.get("CALL_RING_TIMEOUT_SEC", "45")),
        quiet_hours_utc=os.environ.get("QUIET_HOURS_UTC", "").strip(),
        max_direct_tools=int(os.environ.get("MAX_DIRECT_TOOLS", "25")),
    )


def _expand(value: str) -> str:
    """Expand ${VAR} and ${VAR:-default}."""
    return re.sub(
        r"\$\{(\w+)(?::-([^}]*))?\}",
        lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""),
        value,
    )


def load_apps(path: Path) -> dict[str, AppConfig]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    apps = {}
    for name, spec in (raw.get("apps") or {}).items():
        if not re.fullmatch(r"[a-z0-9_-]{1,24}", name):
            raise ValueError(f"App name '{name}' must be lowercase letters, digits, - or _ (max 24)")
        server = spec.get("server") or {}
        command = server.get("command")
        if command == "python":  # use the same interpreter / virtualenv as the agent
            command = sys.executable
        apps[name] = AppConfig(
            name=name,
            description=spec.get("description", name),
            instructions=spec.get("instructions", ""),
            command=command,
            args=[_expand(str(a)) for a in server.get("args", [])],
            env={k: _expand(str(v)) for k, v in (server.get("env") or {}).items()},
            url=_expand(server["url"]) if server.get("url") else None,
            auth_fields=(spec.get("auth") or {}).get("fields", []),
            auth_help=" ".join(str((spec.get("auth") or {}).get("help", "")).split()),
            auth_tools=(spec.get("auth") or {}).get("tools", []),
            confirm=spec.get("confirm", []),
        )
    return apps
