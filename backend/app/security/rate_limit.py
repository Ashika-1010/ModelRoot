"""In-memory per-IP token-bucket rate limiter (M28)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from starlette.requests import Request


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class TokenBucketRateLimiter:
    """Thread-safe in-memory token bucket keyed by direct client IP."""

    def __init__(
        self,
        *,
        capacity: float = 60.0,
        refill_per_second: float = 1.0,
        enabled: bool = True,
        max_tracked_ips: int = 10_000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if refill_per_second < 0:
            raise ValueError(f"refill_per_second must be >= 0, got {refill_per_second}")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self.enabled = bool(enabled)
        self.max_tracked_ips = max(1, int(max_tracked_ips))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, _Bucket] = {}

    def allow(self, client_key: str, *, cost: float = 1.0) -> tuple[bool, float]:
        """Consume *cost* tokens for *client_key*.

        Returns:
            ``(allowed, retry_after_s)`` where ``retry_after_s`` is ``0.0`` when allowed.
        """
        if not self.enabled:
            return True, 0.0

        now = float(self._clock())
        with self._lock:
            if len(self._buckets) >= self.max_tracked_ips and client_key not in self._buckets:
                # Evict oldest stale buckets first so tracked memory stays bounded.
                stale_keys = sorted(
                    self._buckets,
                    key=lambda key: self._buckets[key].last_refill,
                )[: max(1, len(self._buckets) // 4)]
                for k in stale_keys:
                    del self._buckets[k]

            bucket = self._buckets.get(client_key)
            if bucket is None:
                bucket = _Bucket(tokens=self.capacity, last_refill=now)
                self._buckets[client_key] = bucket
            else:
                elapsed = max(0.0, now - bucket.last_refill)
                bucket.tokens = min(
                    self.capacity,
                    bucket.tokens + elapsed * self.refill_per_second,
                )
                bucket.last_refill = now

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return True, 0.0

            deficit = cost - bucket.tokens
            retry_after = deficit / self.refill_per_second if self.refill_per_second > 0 else 60.0
            return False, retry_after

    def reset(self) -> None:
        """Clear all tracked client buckets (for tests)."""
        with self._lock:
            self._buckets.clear()


def extract_client_ip(request: Request) -> str:
    """Extract the direct socket peer host without trusting unverified forwarding headers."""
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"
