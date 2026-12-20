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
    max_llm_calls: int = 12      # per user message, stops runaway loops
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
    return Settings(
        llm_base_url=os.environ.get("FREELLM_BASE_URL", "http://127.0.0.1:5555/v1"),
        llm_api_key=os.environ.get("FREELLM_API_KEY", ""),
        llm_model=os.environ.get("FREELLM_MODEL", "auto:smart"),
        api_keys=keys,
        vault_key=os.environ["VAULT_KEY"],
        db_path=Path(os.environ.get("DB_PATH", ROOT / "data" / "agent.db")),
        apps_file=Path(os.environ.get("APPS_FILE", ROOT / "apps.yaml")),
        cors_origins=_csv(os.environ.get("CORS_ORIGINS", "")),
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
            confirm=spec.get("confirm", []),
        )
    return apps
