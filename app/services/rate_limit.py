"""Sliding-window per-IP rate limiter for write endpoints."""

import asyncio
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


def extract_client_ip(request: Request) -> str:
    """Extract client IP from first X-Forwarded-For entry, else direct client address."""
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        first_entry = forwarded_for.split(",")[0].strip()
        if first_entry:
            return first_entry
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, client_ip: str) -> None:
        """Record a request for client_ip or raise HTTP 429 if limit exceeded."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        async with self._lock:
            timestamps = self._hits[client_ip]
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()
            if len(timestamps) >= self.max_requests:
                retry_after = max(
                    1, int(self.window_seconds - (now - timestamps[0])) + 1
                )
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please wait before submitting again.",
                    headers={"Retry-After": str(retry_after)},
                )
            timestamps.append(now)

    async def reset(self) -> None:
        """Clear all recorded rate-limit buckets."""
        async with self._lock:
            self._hits.clear()

