import time

from fastapi import HTTPException, status
from limits import parse
from limits.storage import MemoryStorage, RedisStorage
from limits.strategies import FixedWindowRateLimiter


class RateLimiterService:
    """Fixed-window per-key rate limiter backed by MemoryStorage (default) or Redis.

    Tiers and their limit strings are declared at construction time so parsing
    happens once, not per request. Storage is shared across all tiers.
    """

    def __init__(self, storage_uri: str, limits_config: dict[str, list[str]]) -> None:
        if not limits_config:
            raise ValueError("limits_config must define at least one tier")

        if storage_uri.startswith(("redis://", "rediss://")):
            storage = RedisStorage(storage_uri)
        else:
            storage = MemoryStorage()

        self._limiter = FixedWindowRateLimiter(storage)
        self._parsed: dict[str, list] = {}
        for tier, limit_strs in limits_config.items():
            if not tier or not limit_strs:
                raise ValueError(
                    f"Rate limit tier {tier!r} has an empty name or empty limit list"
                )
            self._parsed[tier] = [parse(s) for s in limit_strs]

    def check(self, tier: str, key: str) -> None:
        """Enforce all limits for the given tier and key.

        Raises HTTPException(429) with a Retry-After header on the first
        exceeded limit. Called synchronously — MemoryStorage.hit() is a
        GIL-safe dict operation (~5 µs) that does not block the event loop.
        """
        try:
            items = self._parsed[tier]
        except KeyError:
            raise ValueError(f"Unknown rate limit tier: {tier!r}")

        for item in items:
            if not self._limiter.hit(item, key):
                stats = self._limiter.get_window_stats(item, key)
                retry_after = max(1, int(stats.reset_time - time.time()))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
