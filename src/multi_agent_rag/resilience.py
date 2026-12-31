"""Retries, circuit breakers, bulkheads — dependency failure must degrade, not cascade."""
from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    """Per-dependency breaker: closed -> open after N failures -> half-open probe."""

    def __init__(self, name: str, failure_threshold: int = 5, reset_seconds: float = 30.0):
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self._failures = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._failures < self.failure_threshold:
                return "closed"
            return "half_open" if time.monotonic() - self._opened_at >= self.reset_seconds else "open"

    def call(self, fn: Callable[[], T]) -> T:
        if self.state == "open":
            raise CircuitOpenError(f"circuit open for {self.name}")
        try:
            result = fn()
        except Exception:
            with self._lock:
                self._failures += 1
                if self._failures >= self.failure_threshold:
                    self._opened_at = time.monotonic()
            raise
        with self._lock:
            self._failures = 0
        return result


def retry(fn: Callable[[], T], attempts: int = 3, base_delay: float = 0.2,
          retry_on: tuple = (Exception,)) -> T:
    """Exponential backoff with jitter. Only for idempotent operations."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except retry_on as exc:  # noqa: B902
            last = exc
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i) + random.uniform(0, base_delay))
    assert last is not None
    raise last


# Bulkheads: retrieval, LLM and tools cannot starve each other.
BULKHEADS = {
    "retrieval": threading.BoundedSemaphore(32),
    "llm": threading.BoundedSemaphore(16),
    "tools": threading.BoundedSemaphore(16),
}
