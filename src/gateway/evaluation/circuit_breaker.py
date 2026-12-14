"""3-state rolling-window quality circuit breaker (CLOSED -> OPEN -> HALF_OPEN).

Monitors specialist tier quality from async shadow evaluations. If rolling win-rate
falls below the configured SLA threshold, the breaker opens and forces automatic
escalation to the frontier tier until recovery probes succeed.
"""

from __future__ import annotations

import time
from collections import deque
from enum import StrEnum
from threading import Lock
from typing import Any

import structlog

from gateway.metrics import (
    CIRCUIT_BREAKER_STATE,
    CIRCUIT_BREAKER_TRIPS_TOTAL,
    SHADOW_WIN_RATE,
)

logger = structlog.get_logger(__name__)


class BreakerState(StrEnum):
    CLOSED = "closed"
    HALF_OPEN = "half_open"
    OPEN = "open"


_STATE_GAUGE_VALUE = {
    BreakerState.CLOSED: 0,
    BreakerState.HALF_OPEN: 1,
    BreakerState.OPEN: 2,
}


class QualityCircuitBreaker:
    """Thread-safe quality-driven circuit breaker for specialist LLM routing."""

    def __init__(
        self,
        *,
        window_size: int = 20,
        min_samples: int = 5,
        min_win_rate: float = 0.80,
        cooldown_seconds: float = 120.0,
        half_open_success_threshold: int = 3,
        clock=time.monotonic,
    ) -> None:
        self.window_size = window_size
        self.min_samples = min_samples
        self.min_win_rate = min_win_rate
        self.cooldown_seconds = cooldown_seconds
        self.half_open_success_threshold = half_open_success_threshold
        self._clock = clock

        self._lock = Lock()
        self._state = BreakerState.CLOSED
        self._window: deque[bool] = deque(maxlen=window_size)
        self._opened_at: float | None = None
        self._half_open_successes = 0
        self._trip_count = 0
        self._last_trip_reason: str | None = None
        CIRCUIT_BREAKER_STATE.set(_STATE_GAUGE_VALUE[self._state])

    def _maybe_advance_from_open(self) -> None:
        if self._state == BreakerState.OPEN and self._opened_at is not None:
            if (self._clock() - self._opened_at) >= self.cooldown_seconds:
                self._state = BreakerState.HALF_OPEN
                self._half_open_successes = 0
                CIRCUIT_BREAKER_STATE.set(_STATE_GAUGE_VALUE[self._state])
                logger.info("circuit_breaker.half_open", cooldown_seconds=self.cooldown_seconds)

    @property
    def state(self) -> BreakerState:
        with self._lock:
            self._maybe_advance_from_open()
            return self._state

    @property
    def rolling_win_rate(self) -> float | None:
        with self._lock:
            if not self._window:
                return None
            return round(sum(self._window) / len(self._window), 4)

    def allow_specialist(self) -> bool:
        """Return True if specialist routing is permitted, False to force frontier fallback."""
        with self._lock:
            self._maybe_advance_from_open()
            return self._state != BreakerState.OPEN

    def record_outcome(self, passed: bool, reason: str = "") -> BreakerState:
        """Record one shadow evaluation verdict (True = specialist met frontier SLA)."""
        with self._lock:
            self._maybe_advance_from_open()
            self._window.append(bool(passed))
            win_rate = sum(self._window) / len(self._window)
            SHADOW_WIN_RATE.set(win_rate)

            if self._state == BreakerState.HALF_OPEN:
                if passed:
                    self._half_open_successes += 1
                    if self._half_open_successes >= self.half_open_success_threshold:
                        self._state = BreakerState.CLOSED
                        self._opened_at = None
                        self._window.clear()
                        self._window.extend([True] * self._half_open_successes)
                        CIRCUIT_BREAKER_STATE.set(_STATE_GAUGE_VALUE[self._state])
                        logger.info("circuit_breaker.closed_recovered")
                else:
                    self._trip_locked(
                        f"half_open_probe_failed ({reason or 'quality_below_sla'})"
                    )
                return self._state

            if (
                self._state == BreakerState.CLOSED
                and len(self._window) >= self.min_samples
                and win_rate < self.min_win_rate
            ):
                self._trip_locked(
                    f"rolling_win_rate({win_rate:.2f})<sla({self.min_win_rate:.2f})"
                )

            return self._state

    def _trip_locked(self, reason: str) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()
        self._half_open_successes = 0
        self._trip_count += 1
        self._last_trip_reason = reason
        CIRCUIT_BREAKER_STATE.set(_STATE_GAUGE_VALUE[self._state])
        CIRCUIT_BREAKER_TRIPS_TOTAL.inc()
        logger.warning("circuit_breaker.opened", reason=reason, trip_count=self._trip_count)

    def reset(self) -> None:
        """Manual ops override to close the breaker and clear the rolling window."""
        with self._lock:
            self._state = BreakerState.CLOSED
            self._opened_at = None
            self._half_open_successes = 0
            self._window.clear()
            self._last_trip_reason = None
            CIRCUIT_BREAKER_STATE.set(_STATE_GAUGE_VALUE[self._state])
            SHADOW_WIN_RATE.set(1.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._maybe_advance_from_open()
            win_rate = (
                round(sum(self._window) / len(self._window), 4) if self._window else None
            )
            cooldown_remaining = 0.0
            if self._state == BreakerState.OPEN and self._opened_at is not None:
                cooldown_remaining = max(
                    0.0, round(self.cooldown_seconds - (self._clock() - self._opened_at), 1)
                )
            return {
                "state": self._state.value,
                "window_samples": len(self._window),
                "window_size": self.window_size,
                "min_samples": self.min_samples,
                "min_win_rate_sla": self.min_win_rate,
                "rolling_win_rate": win_rate,
                "trip_count": self._trip_count,
                "last_trip_reason": self._last_trip_reason,
                "cooldown_remaining_sec": cooldown_remaining,
            }
