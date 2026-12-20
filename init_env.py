"""Create .env with a fresh API key and encryption key. Never overwrites an existing .env."""
import secrets
from pathlib import Path

from cryptography.fernet import Fernet

root = Path(__file__).resolve().parent
target = root / ".env"
if target.exists():
    raise SystemExit(".env already exists; leaving it as it is.")

api_key = "ah-" + secrets.token_urlsafe(32)
text = (root / ".env.example").read_text(encoding="utf-8")
text = text.replace("AGENT_API_KEYS=", f"AGENT_API_KEYS={api_key}:me")
text = text.replace("VAULT_KEY=", f"VAULT_KEY={Fernet.generate_key().decode()}")
target.write_text(text, encoding="utf-8")

print("Created .env")
print(f"Your agent API key: {api_key}")
print("Now paste your freellmapi unified key into FREELLM_API_KEY.")
