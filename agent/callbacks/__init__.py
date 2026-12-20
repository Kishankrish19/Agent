"""Autonomous outbound callback dispatcher and Android FCM HTTP v1 wake-ring client."""
from .push import FCMClient, build_wake_ring_payload

__all__ = ["FCMClient", "build_wake_ring_payload", "in_quiet_hours"]


def __getattr__(name: str):
    if name == "in_quiet_hours":
        from .dispatcher import in_quiet_hours

        return in_quiet_hours
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
