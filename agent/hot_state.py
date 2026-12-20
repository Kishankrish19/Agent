"""Redis 7 hot-state layer: call state, turn buffers, atomic barge-in epoch, locks, callback stream."""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import ResponseError

log = logging.getLogger("agent.hot_state")

CALL_STATE_TTL_SEC = 7200
CALL_TURNS_TTL_SEC = 86400
MAX_CALL_TURNS = 60
CALLBACK_STREAM_KEY = "callbacks:outbound"
CALLBACK_GROUP_NAME = "callback-dispatchers"
CALLBACK_STREAM_MAXLEN = 1000
MOBILE_PRESENCE_TTL_SEC = 60

# Atomically bump turn_epoch and record barge-in metadata so overlapping
# interrupt events never regress epoch or race with in-flight TTS chunks.
_BUMP_EPOCH_AND_BARGE_IN_LUA = """
local epoch = redis.call('INCR', KEYS[1])
redis.call('HSET', KEYS[2], 'turn_epoch', epoch, 'barge_in_at', ARGV[1], 'barge_in_utterance_id', ARGV[2])
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
redis.call('EXPIRE', KEYS[2], tonumber(ARGV[3]))
return epoch
"""

# Safe compare-and-delete lock release so a late worker never removes another owner's lock.
_RELEASE_LOCK_IF_OWNER_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

# Atomically compare-and-swap call state against an allowed CSV set (prevents /answer, /decline, timeout races).
_TRANSITION_CALL_STATE_LUA = """
local cur = redis.call('HGET', KEYS[1], 'state') or ''
for allowed in string.gmatch(ARGV[1], '([^,]+)') do
  if cur == allowed then
    redis.call('HSET', KEYS[1], 'state', ARGV[2], 'updated_at', ARGV[3])
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
    return 1
  end
end
return 0
"""


class HotState:
    def __init__(self, redis_url: str, max_connections: int = 20):
        self._url = redis_url
        self._max_connections = max_connections
        self._client: aioredis.Redis | None = None
        self._bump_epoch_script = None
        self._release_lock_script = None
        self._transition_state_script = None

    @property
    def client(self) -> aioredis.Redis:
        if self._client is None:
            raise RuntimeError("HotState is not started")
        return self._client

    async def start(self) -> None:
        self._client = aioredis.from_url(
            self._url,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
            max_connections=self._max_connections,
        )
        self._bump_epoch_script = self._client.register_script(_BUMP_EPOCH_AND_BARGE_IN_LUA)
        self._release_lock_script = self._client.register_script(_RELEASE_LOCK_IF_OWNER_LUA)
        self._transition_state_script = self._client.register_script(_TRANSITION_CALL_STATE_LUA)
        await self._client.ping()
        await self.ensure_callback_group()
        log.info("Redis hot state connected")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def ping(self) -> bool:
        if self._client is None:
            return False
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    # --- call state & turn epoch ---------------------------------------------
    @staticmethod
    def _state_key(call_id: str) -> str:
        return f"call:state:{call_id}"

    @staticmethod
    def _epoch_key(call_id: str) -> str:
        return f"call:epoch:{call_id}"

    @staticmethod
    def _turns_key(call_id: str) -> str:
        return f"call:turns:{call_id}"

    @staticmethod
    def _lock_key(name: str) -> str:
        return f"call:lock:{name}"

    async def set_call_state(self, call_id: str, fields: dict[str, Any], ttl: int = CALL_STATE_TTL_SEC) -> None:
        encoded = {
            k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            for k, v in fields.items()
        }
        key = self._state_key(call_id)
        pipe = self.client.pipeline(transaction=True)
        pipe.hset(key, mapping=encoded)
        pipe.expire(key, ttl)
        await pipe.execute()

    async def get_call_state(self, call_id: str) -> dict[str, str]:
        return await self.client.hgetall(self._state_key(call_id))

    async def transition_call_state(
        self,
        call_id: str,
        allowed_from: tuple[str, ...],
        new_state: str,
        ttl: int = CALL_STATE_TTL_SEC,
    ) -> bool:
        """Atomically transition call:state:{call_id}.state only if current state is allowed."""
        ok = await self._transition_state_script(
            keys=[self._state_key(call_id)],
            args=[",".join(allowed_from), new_state, f"{time.time():.6f}", str(ttl)],
        )
        return bool(ok)

    async def get_turn_epoch(self, call_id: str) -> int:
        raw = await self.client.get(self._epoch_key(call_id))
        return int(raw) if raw is not None else 0

    async def bump_epoch_and_mark_barge_in(
        self, call_id: str, utterance_id: str = "", ttl: int = CALL_STATE_TTL_SEC
    ) -> int:
        ts = f"{time.time():.6f}"
        result = await self._bump_epoch_script(
            keys=[self._epoch_key(call_id), self._state_key(call_id)],
            args=[ts, utterance_id, str(ttl)],
        )
        return int(result)

    # --- rolling turn buffer -------------------------------------------------
    async def append_turn(self, call_id: str, turn: dict[str, Any], ttl: int = CALL_TURNS_TTL_SEC) -> None:
        key = self._turns_key(call_id)
        pipe = self.client.pipeline(transaction=True)
        pipe.rpush(key, json.dumps(turn))
        pipe.ltrim(key, -MAX_CALL_TURNS, -1)
        pipe.expire(key, ttl)
        await pipe.execute()

    async def get_turns(self, call_id: str) -> list[dict[str, Any]]:
        rows = await self.client.lrange(self._turns_key(call_id), 0, -1)
        return [json.loads(r) for r in rows]

    # --- short-TTL locks -----------------------------------------------------
    async def acquire_lock(self, name: str, ttl_ms: int = 3000) -> str | None:
        owner = uuid.uuid4().hex
        acquired = await self.client.set(self._lock_key(name), owner, nx=True, px=ttl_ms)
        return owner if acquired else None

    async def release_lock(self, name: str, owner: str) -> bool:
        deleted = await self._release_lock_script(keys=[self._lock_key(name)], args=[owner])
        return bool(deleted)

    # --- autonomous outbound callback stream --------------------------------
    async def ensure_callback_group(self) -> None:
        try:
            await self.client.xgroup_create(
                name=CALLBACK_STREAM_KEY,
                groupname=CALLBACK_GROUP_NAME,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def enqueue_callback(self, payload: dict[str, Any]) -> str:
        fields = {
            k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            for k, v in payload.items()
        }
        return await self.client.xadd(
            CALLBACK_STREAM_KEY,
            fields,
            maxlen=CALLBACK_STREAM_MAXLEN,
            approximate=True,
        )

    async def read_callbacks(self, consumer: str, count: int = 5, block_ms: int = 1000):
        return await self.client.xreadgroup(
            groupname=CALLBACK_GROUP_NAME,
            consumername=consumer,
            streams={CALLBACK_STREAM_KEY: ">"},
            count=count,
            block=block_ms,
        )

    async def ack_callback(self, entry_id: str) -> int:
        return int(await self.client.xack(CALLBACK_STREAM_KEY, CALLBACK_GROUP_NAME, entry_id))

    # --- mobile presence -----------------------------------------------------
    async def set_mobile_presence(
        self, user_id: str, status: str = "online", ttl: int = MOBILE_PRESENCE_TTL_SEC
    ) -> None:
        await self.client.set(f"presence:mobile:{user_id}", status, ex=ttl)

    async def get_mobile_presence(self, user_id: str) -> str | None:
        return await self.client.get(f"presence:mobile:{user_id}")
