"""CLI smoke helper to enqueue a synthetic outbound callback onto Redis callbacks:outbound."""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.config import load_settings  # noqa: E402
from agent.hot_state import HotState  # noqa: E402


async def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Trigger a test autonomous callback")
    parser.add_argument("--user-id", default="me")
    parser.add_argument("--task-id", default="")
    parser.add_argument("--reason", default="approval_required", choices=["approval_required", "task_completed", "blocker", "error_critical"])
    parser.add_argument("--urgency", default="high", choices=["normal", "high", "critical"])
    parser.add_argument("--summary", default="Synthetic Phase E test callback.")
    parser.add_argument("--approval-id", default="")
    args = parser.parse_args()

    s = load_settings()
    if not s.redis_url:
        print("ERROR: REDIS_URL not set", file=sys.stderr)
        return 1
    hs = HotState(s.redis_url)
    await hs.start()
    try:
        entry_id = await hs.enqueue_callback({
            "user_id": args.user_id,
            "task_id": args.task_id,
            "reason": args.reason,
            "urgency": args.urgency,
            "summary": args.summary,
            "approval_id": args.approval_id,
        })
        print(f"Enqueued callbacks:outbound entry_id={entry_id}")
    finally:
        await hs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
