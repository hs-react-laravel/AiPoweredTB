"""Elapsed-time logging for long structure passes."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

BarProgress = Callable[[int, int], None]


class ProgressLog:
    """Timestamped lines on stderr so HTTP stdout stays clean if redirected."""

    def __init__(self, *, enabled: bool = True, stream=None) -> None:
        self.enabled = enabled
        self._stream = sys.stderr if stream is None else stream
        self._t0 = time.monotonic()

    def log(self, message: str) -> None:
        if not self.enabled:
            return
        elapsed = time.monotonic() - self._t0
        print(f"[{elapsed:7.1f}s] {message}", file=self._stream, flush=True)

    def bar_callback(self, label: str, *, every: int = 25_000) -> BarProgress:
        """Fire on the first bar, every ``every`` bars, and the last bar."""

        last_pct = -1.0

        def report(index: int, total: int) -> None:
            nonlocal last_pct
            if not self.enabled or total < 1:
                return
            done = index + 1
            if done != 1 and done != total and done % every != 0:
                return
            pct = 100.0 * done / total
            if pct - last_pct < 4.9 and done not in (1, total):
                return
            last_pct = pct
            self.log(f"{label}: {done:,}/{total:,} bars ({pct:.1f}%)")

        return report