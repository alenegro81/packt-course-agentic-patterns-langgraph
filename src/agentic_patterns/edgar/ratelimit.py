"""Thread-safe request spacing for SEC EDGAR.

SEC's fair-access policy caps each client at 10 requests/second across `www.sec.gov` and
`data.sec.gov`. One limiter instance must therefore wrap every EDGAR request the process makes,
whichever module makes it.

Adapted from graphrag-benchmark `services/edgar/ratelimit.py`.
"""

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Spaces calls evenly at `rate` per second (smoothed, not bursty)."""

    def __init__(
        self,
        rate: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self._interval = 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            start = max(now, self._next_slot)
            self._next_slot = start + self._interval
            delay = start - now
        if delay > 0:
            self._sleep(delay)
