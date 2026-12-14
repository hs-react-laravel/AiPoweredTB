"""Small HTTP getter with retries for archive and REST reads."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping

from data.errors import ArchiveNotFound, DataError, DataSourceUnavailable

USER_AGENT = "aiPoweredTB/0.1"
_RETRYABLE = frozenset({429, 418, 500, 502, 503, 504})


def get_bytes(url: str, *, timeout: float = 60, retries: int = 5) -> bytes:
    delay = 0.5
    last: Exception | None = None
    for _ in range(retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise ArchiveNotFound(url) from exc
            if exc.code == 451:
                raise DataSourceUnavailable("binance", exc.code, url) from exc
            if exc.code in _RETRYABLE:
                last = exc
                time.sleep(delay)
                delay = min(delay * 2, 8)
                continue
            raise DataError(f"HTTP {exc.code} for {url}") from exc
        except urllib.error.URLError as exc:
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 8)
    raise DataError(f"failed to fetch {url}: {last}")


def get_text(url: str, *, timeout: float = 60) -> str:
    return get_bytes(url, timeout=timeout).decode("utf-8")


def get_json(url: str, params: Mapping[str, object] | None = None, *, timeout: float = 30) -> object:
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    return json.loads(get_bytes(url, timeout=timeout))
