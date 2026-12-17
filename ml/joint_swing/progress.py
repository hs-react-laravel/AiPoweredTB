"""Console progress helpers for long joint inference runs."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


@contextmanager
def timed_step(label: str, *, emit=log) -> Iterator[None]:
    emit(f"{label} ...")
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        emit(f"{label} done ({elapsed:.1f}s)")