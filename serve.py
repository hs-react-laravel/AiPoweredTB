"""Serve an OHLC chart with micro, intermediate, and major swing structure.

Run from the repository root:

    python serve.py

The page draws stored candles in the TradingView candlestick style and overlays
the three ATR directional-change scales: 1, 2.5, and 5 ATR. Drag to pan and
scroll to zoom. Swings are detected once on the full series and cached beside
the candle parquet so a restart does not recompute them until the series moves.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from data.availability import format_utc
from data.errors import DataError
from feature_store import FeatureStore
from ml.trend_scanner import TrendScanError
from structure import detect_scales, read_structure
from structure.progress import ProgressLog
from structure.structure_cache import cache_path as structure_cache_path
from structure.structure_cache import load as load_structure_cache
from structure.structure_cache import save as save_structure_cache

DEFAULT_LIMIT = 1400
MIN_LIMIT = 50
MAX_LIMIT = 2500
_OHLC = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__SYMBOL__ __TIMEFRAME__</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #131722;
    --panel: #1e222d;
    --line: #2a2e39;
    --text: #d1d4dc;
    --muted: #787b86;
    --up: #089981;
    --down: #f23645;
    --bull: #089981;
    --bear: #f23645;
    --neutral: #b2b5be;
    --trend: #6ea8fe;
    --reversion: #f5a524;
    --flat: #b2b5be;
    --support: #089981;
    --resistance: #f23645;
    --bos: #6ea8fe;
    --choch: #f5a524;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 14px/1.4 "Segoe UI", sans-serif;
    overflow: hidden;
  }
  .layout {
    display: flex;
    flex-direction: column;
    height: 100vh;
  }
  main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  header, .chart-wrap { min-width: 0; }
  header {
    display: flex;
    justify-content: space-between;
    gap: 16px;
    align-items: flex-end;
    padding: 16px 18px 10px;
  }
  h1 { margin: 0; font-size: 18px; font-weight: 650; letter-spacing: 0.01em; }
  h1 span { color: var(--muted); font-weight: 500; }
  .hint, #range, .legend { margin: 4px 0 0; color: var(--muted); font-size: 12px; }
  .legend .major { color: #4ade80; }
  .legend .intermediate { color: #60a5fa; }
  .legend .micro { color: #c084fc; }
  .controls { display: flex; gap: 8px; }
  button {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 6px 10px;
    font: inherit;
    cursor: pointer;
  }
  button:hover { border-color: #465066; }
  .chart-wrap { flex: 1; min-height: 0; padding: 0 8px 8px 12px; }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; touch-action: none; }
</style>
</head>
<body>
<div class="layout">
  <main>
    <header>
      <div>
        <h1>__SYMBOL__ <span>__TIMEFRAME__</span></h1>
        <p class="hint">Drag to pan, scroll to zoom.</p>
        <p class="legend"><span class="major">Major 5 ATR</span> · <span class="intermediate">Intermediate 2.5 ATR</span> · <span class="micro">Micro 1 ATR</span></p>
        <p id="range"></p>
      </div>
      <div class="controls">
        <button type="button" id="older">Older</button>
        <button type="button" id="newer">Newer</button>
        <button type="button" id="latest">Latest</button>
      </div>
    </header>
    <div class="chart-wrap"><canvas id="chart" aria-label="Price bars"></canvas></div>
  </main>
</div>
<script>
const PAD = { l: 16, r: 78, t: 96, b: 36 };
const MAX_LIMIT = 2500;
const UP = "#089981";
const DOWN = "#f23645";
const SCALE_ORDER = ["major", "intermediate", "micro"];
const SCALE_STYLE = {
  major: { stroke: "#4ade80", alpha: 0.95, width: 2.5, dash: [], dot: 3.4, label: true },
  intermediate: { stroke: "#60a5fa", alpha: 0.88, width: 1.75, dash: [], dot: 2.8, label: true },
  micro: { stroke: "#c084fc", alpha: 0.78, width: 1.0, dash: [], dot: 2.0, label: false },
};

const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");
const state = {
  bars: [],
  swings: { major: [], intermediate: [], micro: [] },
  start: 0,
  total: 0,
  anchor: 0,
  px: 8,
  drawn: [],
  loading: false,
  pending: false,
  token: 0,
  drag: null,
};

function cssSize() {
  const rect = canvas.getBoundingClientRect();
  return { w: rect.width, h: rect.height };
}

function visibleCount() {
  const { w } = cssSize();
  return Math.max(8, Math.floor((w - PAD.l - PAD.r) / state.px));
}

function applyData(data) {
  state.bars = data.bars;
  state.swings = data.swings || { major: [], intermediate: [], micro: [] };
  state.start = data.start;
  state.total = data.total;
}

async function getJson(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || response.statusText);
  return payload;
}

function settleEdges() {
  const maxAnchor = Math.max(0, state.bars.length - visibleCount());
  if (state.start <= 0) state.anchor = Math.max(0, state.anchor);
  if (state.start + state.bars.length >= state.total) state.anchor = Math.min(maxAnchor, state.anchor);
}

function viewAnchor() {
  const maxAnchor = Math.max(0, state.bars.length - visibleCount());
  return Math.min(maxAnchor, Math.max(0, state.anchor));
}

function formatPrice(value) {
  return Number(value).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function resize() {
  const { w, h } = cssSize();
  if (w < 10 || h < 10) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function niceStep(span) {
  const rough = span / 6;
  if (!Number.isFinite(rough) || rough <= 0) return 1;
  const pow = 10 ** Math.floor(Math.log10(rough));
  const scaled = rough / pow;
  const nice = scaled >= 5 ? 5 : scaled >= 2 ? 2 : 1;
  return nice * pow;
}

function draw() {
  const { w, h } = cssSize();
  if (w < 10 || h < 10 || !state.bars.length) return;
  settleEdges();
  const anchor = viewAnchor();
  const count = Math.min(visibleCount(), state.bars.length - anchor);
  const view = state.bars.slice(anchor, anchor + count);
  state.drawn = view;
  ctx.fillStyle = "#131722";
  ctx.fillRect(0, 0, w, h);
  if (!view.length) return;

  const startIndex = state.start + anchor;
  const endIndex = startIndex + view.length;
  let low = Infinity;
  let high = -Infinity;
  for (const bar of view) {
    if (bar.low < low) low = bar.low;
    if (bar.high > high) high = bar.high;
  }
  for (const name of SCALE_ORDER) {
    for (const swing of state.swings[name] || []) {
      if (swing.pivot < startIndex || swing.pivot >= endIndex) continue;
      if (swing.price < low) low = swing.price;
      if (swing.price > high) high = swing.price;
    }
  }
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.002 || 1;
  const y0 = low - pad;
  const y1 = high + pad;
  const plotTop = PAD.t;
  const plotBottom = h - PAD.b;
  const plotRight = w - PAD.r;
  const plotH = Math.max(1, plotBottom - plotTop);
  const yOf = (price) => plotTop + (1 - (price - y0) / (y1 - y0)) * plotH;
  const xOf = (i) => PAD.l + i * state.px + state.px / 2;
  const xAt = (globalIndex) => xOf(globalIndex - startIndex);

  ctx.font = "12px Segoe UI";
  ctx.strokeStyle = "#2a2e39";
  ctx.fillStyle = "#787b86";
  ctx.lineWidth = 1;
  ctx.textAlign = "left";
  const step = niceStep(y1 - y0);
  const firstTick = Math.ceil(y0 / step) * step;
  for (let price = firstTick; price <= y1; price += step) {
    const y = yOf(price);
    ctx.beginPath();
    ctx.moveTo(PAD.l, y);
    ctx.lineTo(w - PAD.r, y);
    ctx.stroke();
    ctx.fillText(formatPrice(price), w - PAD.r + 8, y + 4);
  }

  for (const name of SCALE_ORDER) {
    drawScaleSwings(name, startIndex, endIndex, xAt, yOf, plotTop, plotBottom, plotRight);
  }

  view.forEach((bar, i) => {
    const x = xOf(i);
    const up = bar.close >= bar.open;
    const color = up ? UP : DOWN;
    const yHigh = yOf(bar.high);
    const yLow = yOf(bar.low);
    const top = Math.round(Math.min(yOf(bar.open), yOf(bar.close)));
    const bodyH = Math.max(1, Math.abs(Math.round(yOf(bar.close)) - Math.round(yOf(bar.open))));
    const bodyW = Math.max(1, Math.min(state.px - 2, Math.round(state.px * 0.72)));
    const left = Math.round(x - bodyW / 2);
    const wickX = Math.round(x) + 0.5;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(wickX, Math.round(yHigh));
    ctx.lineTo(wickX, Math.round(yLow));
    ctx.stroke();
    ctx.fillRect(left, top, bodyW, bodyH);
  });

  ctx.font = "12px Segoe UI";
  ctx.fillStyle = "#8b95a8";
  ctx.textAlign = "left";
  const stamps = [0, Math.floor((view.length - 1) / 2), view.length - 1];
  let lastRight = -Infinity;
  for (const i of stamps) {
    const label = view[i].time.slice(5, 16).replace("T", " ");
    const width = ctx.measureText(label).width;
    let x = xOf(i) - width / 2;
    x = Math.max(PAD.l, Math.min(w - PAD.r - width, x));
    if (x < lastRight + 8) continue;
    ctx.fillText(label, x, h - 10);
    lastRight = x + width;
  }
  const first = view[0].time.slice(5, 16).replace("T", " ");
  const last = view[view.length - 1].time.slice(5, 16).replace("T", " ");
  document.getElementById("range").textContent =
    first + " – " + last + " UTC  ·  " + view.length + " bars";
}

function drawScaleSwings(scale, startIndex, endIndex, xAt, yOf, plotTop, plotBottom, plotRight) {
  const style = SCALE_STYLE[scale];
  const swings = (state.swings[scale] || []).filter((row) => row.confirm < endIndex && row.pivot < endIndex);
  if (!swings.length || !style) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(PAD.l, plotTop, plotRight - PAD.l, plotBottom - plotTop);
  ctx.clip();
  ctx.lineJoin = "round";
  ctx.setLineDash(style.dash);
  ctx.strokeStyle = style.stroke;
  ctx.globalAlpha = style.alpha;
  ctx.lineWidth = style.width;
  for (let i = 1; i < swings.length; i++) {
    const prev = swings[i - 1];
    const swing = swings[i];
    ctx.beginPath();
    ctx.moveTo(xAt(prev.pivot), yOf(prev.price));
    ctx.lineTo(xAt(swing.pivot), yOf(swing.price));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
  const showLabels = style.label && state.px >= (scale === "major" ? 5 : 7);
  ctx.font = (scale === "major" ? "600 11px" : "600 10px") + " Segoe UI";
  ctx.textAlign = "center";
  for (const swing of swings) {
    if (swing.pivot < startIndex || swing.pivot >= endIndex) continue;
    const x = xAt(swing.pivot);
    const y = yOf(swing.price);
    ctx.fillStyle = style.stroke;
    ctx.beginPath();
    ctx.arc(x, y, style.dot, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(19,23,34,0.85)";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    if (!showLabels || !swing.relation) continue;
    ctx.fillStyle = style.stroke;
    const labelY = swing.direction === "up" ? y - 8 : y + 12;
    ctx.fillText(swing.relation, x, labelY);
  }
  ctx.restore();
}

function localIndex(x) {
  if (x < PAD.l || !state.drawn.length) return null;
  const i = Math.floor((x - PAD.l) / state.px);
  if (i < 0 || i >= state.drawn.length) return null;
  return i;
}

function windowSpec(globalLeft) {
  const count = visibleCount();
  const span = Math.min(MAX_LIMIT, Math.max(count + 800, 1400));
  let end = Math.min(state.total, Math.max(count, globalLeft + Math.floor(span * 0.7)));
  if (end - span > globalLeft) end = Math.min(state.total, globalLeft + span);
  end = Math.max(end, Math.min(state.total, globalLeft + count));
  return { end, limit: span };
}

async function ensureLoaded() {
  if (!state.bars.length) return;
  if (state.loading) {
    state.pending = true;
    return;
  }
  const count = visibleCount();
  const globalLeft = state.start + state.anchor;
  const globalRight = globalLeft + count;
  const loadedRight = state.start + state.bars.length;
  const slack = 40;
  const needLeft = state.start > 0 && globalLeft < state.start + slack;
  const needRight = loadedRight < state.total && globalRight > loadedRight - slack;
  if (!needLeft && !needRight) return;
  state.loading = true;
  const token = ++state.token;
  const spec = windowSpec(Math.max(0, globalLeft));
  try {
    const data = await getJson("/api/bars?end=" + spec.end + "&limit=" + spec.limit);
    if (token !== state.token) return;
    const keep = state.start + state.anchor;
    applyData(data);
    state.anchor = keep - state.start;
    settleEdges();
    draw();
  } catch (error) {
    document.getElementById("range").textContent = error.message;
  } finally {
    if (token === state.token) state.loading = false;
    if (state.pending) {
      state.pending = false;
      ensureLoaded();
    }
  }
}

function panBy(bars) {
  state.anchor += bars;
  settleEdges();
  draw();
  ensureLoaded();
}

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  state.drag = { x: event.offsetX, anchor: state.anchor };
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.drag) return;
  const delta = event.offsetX - state.drag.x;
  state.anchor = state.drag.anchor - Math.round(delta / state.px);
  settleEdges();
  draw();
  ensureLoaded();
});

canvas.addEventListener("pointerup", (event) => {
  state.drag = null;
  ensureLoaded();
  canvas.releasePointerCapture(event.pointerId);
});

canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const index = localIndex(event.offsetX);
  const bar = index == null ? state.drawn[0] : state.drawn[index];
  if (!bar) return;
  const factor = event.deltaY > 0 ? 0.9 : 1.12;
  state.px = Math.min(28, Math.max(4, state.px * factor));
  const local = Math.max(0, Math.floor((event.offsetX - PAD.l) / state.px));
  state.anchor = bar.index - local - state.start;
  settleEdges();
  draw();
  ensureLoaded();
}, { passive: false });

document.getElementById("older").addEventListener("click", () => panBy(-Math.ceil(visibleCount() / 2)));
document.getElementById("newer").addEventListener("click", () => panBy(Math.ceil(visibleCount() / 2)));
document.getElementById("latest").addEventListener("click", async () => {
  const data = await getJson("/api/bars?limit=1400");
  applyData(data);
  state.anchor = Math.max(0, state.bars.length - visibleCount());
  settleEdges();
  draw();
});

new ResizeObserver(() => resize()).observe(canvas.parentElement);

async function boot() {
  try {
    const data = await getJson("/api/bars?limit=1400");
    applyData(data);
    state.anchor = Math.max(0, state.bars.length - 80);
    resize();
    state.anchor = Math.max(0, state.bars.length - visibleCount());
    draw();
  } catch (error) {
    document.getElementById("range").textContent = error.message;
  }
}

boot();
</script>
</body>
</html>
"""


class ChartSeries:
    """Stored candles and the three directional-change swing scales."""

    def __init__(
        self,
        candles: pd.DataFrame,
        *,
        symbol: str,
        timeframe: str,
        structure_cache: Path | None = None,
        progress: ProgressLog | None = None,
    ) -> None:
        missing = [name for name in _OHLC if name not in candles.columns]
        if missing:
            raise TrendScanError(f"candles are missing {', '.join(missing)}")
        frame = candles.loc[:, list(_OHLC)].sort_values(["open_time_ms", "available_at_ms"], kind="mergesort")
        self.candles = frame.drop_duplicates("open_time_ms", keep="last").reset_index(drop=True)
        if self.candles.empty:
            raise TrendScanError(f"no candles stored for {symbol} {timeframe}")
        self.symbol = symbol
        self.timeframe = timeframe
        self._lock = threading.Lock()
        self.structure_cache = structure_cache
        self.progress = progress or ProgressLog(enabled=False)
        self.structure_from_cache = False
        self._swings_by_scale = self._load_or_detect_swings()

    def _load_or_detect_swings(self) -> dict[str, list[dict]]:
        if self.structure_cache is not None:
            self.progress.log(f"structure cache: {self.structure_cache}")
            cached = load_structure_cache(self.structure_cache, self.candles)
            if cached is not None:
                self.structure_from_cache = True
                size_mb = self.structure_cache.stat().st_size / (1024 * 1024)
                self.progress.log(
                    f"structure cache hit ({size_mb:.1f} MiB) — skipped multi-scale detection"
                )
                return cached
            self.progress.log("structure cache miss — computing multi-scale swings")
        else:
            self.progress.log("no structure cache path — computing multi-scale swings")
        built = self._detect_swings()
        if self.structure_cache is not None:
            self.progress.log(f"writing structure cache to {self.structure_cache.name}")
            save_structure_cache(self.structure_cache, self.candles, built)
            self.progress.log("structure cache saved")
        return built

    def window(self, *, end: int | None, limit: int) -> dict:
        """OHLC bars and visible swings in ``[start, end)``."""

        with self._lock:
            total = len(self.candles)
            size = min(MAX_LIMIT, max(MIN_LIMIT, int(limit)))
            stop = total if end is None else min(total, max(0, int(end)))
            start = max(0, stop - size)
            bars = [] if start == stop else self._rows(start, stop)
            swings = {} if start == stop else self._swings(start, stop)
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "total": total,
            "start": start,
            "end": stop,
            "bars": bars,
            "swings": swings,
        }

    def _detect_swings(self) -> dict[str, list[dict]]:
        """One zigzag path per scale, with the relation printed at confirmation."""

        self.progress.log("detect_scales: micro, intermediate, major")
        scales = detect_scales(self.candles, progress=self.progress)
        if len(scales) != 3:
            raise TrendScanError("multi-scale structure expects micro, intermediate, and major swings")
        built: dict[str, list[dict]] = {}
        for scale in scales:
            self.progress.log(f"{scale.name}: read_structure for swing labels")
            states = read_structure(
                self.candles,
                scale.swings,
                on_progress=self.progress.bar_callback(f"{scale.name} structure"),
            )
            if len(states) != len(self.candles):
                raise TrendScanError(f"{scale.name} structure is not aligned with the candles")
            rows: list[dict] = []
            for swing in scale.swings:
                relation = states[swing.confirm_index].relation if 0 <= swing.confirm_index < len(states) else ""
                rows.append(
                    {
                        "pivot": int(swing.pivot_index),
                        "confirm": int(swing.confirm_index),
                        "price": round(float(swing.pivot_price), 8),
                        "direction": swing.direction,
                        "relation": relation,
                    }
                )
            built[scale.name] = rows
            self.progress.log(f"{scale.name}: packed {len(rows):,} swing records for the chart")
        self.progress.log("multi-scale structure ready")
        return built

    def _swings(self, start: int, stop: int) -> dict[str, list[dict]]:
        """Swings whose path crosses the visible window."""

        visible: dict[str, list[dict]] = {}
        for name, swings in self._swings_by_scale.items():
            keep: list[dict] = []
            for index, swing in enumerate(swings):
                if swing["confirm"] >= stop or swing["pivot"] >= stop:
                    continue
                nxt = None
                if index + 1 < len(swings) and swings[index + 1]["confirm"] < stop:
                    nxt = swings[index + 1]["pivot"]
                if swing["pivot"] < start and (nxt is None or nxt < start):
                    continue
                keep.append(swing)
            visible[name] = keep
        return visible

    def _rows(self, start: int, stop: int) -> list[dict]:
        chunk = self.candles.iloc[start:stop]
        times = chunk["open_time_ms"].to_numpy(dtype=np.int64)
        opens = chunk["open"].to_numpy(dtype=np.float64)
        highs = chunk["high"].to_numpy(dtype=np.float64)
        lows = chunk["low"].to_numpy(dtype=np.float64)
        closes = chunk["close"].to_numpy(dtype=np.float64)
        rows = []
        for offset, index in enumerate(range(start, stop)):
            rows.append(
                {
                    "index": index,
                    "time": format_utc(int(times[offset])),
                    "open": round(float(opens[offset]), 8),
                    "high": round(float(highs[offset]), 8),
                    "low": round(float(lows[offset]), 8),
                    "close": round(float(closes[offset]), 8),
                }
            )
        return rows


def _html_escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class _Handler(BaseHTTPRequestHandler):
    series: ChartSeries

    def do_GET(self) -> None:
        try:
            self._route()
        except (DataError, ValueError) as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(400, "application/json", body)

    def _route(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            page = PAGE.replace("__SYMBOL__", _html_escape(self.series.symbol)).replace(
                "__TIMEFRAME__",
                _html_escape(self.series.timeframe),
            )
            self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))
            return
        if parsed.path != "/api/bars":
            self._send(404, "text/plain; charset=utf-8", b"not found")
            return
        query = parse_qs(parsed.query)
        end = int(query["end"][0]) if "end" in query else None
        limit = int(query["limit"][0]) if "limit" in query else DEFAULT_LIMIT
        payload = json.dumps(self.series.window(end=end, limit=limit)).encode("utf-8")
        self._send(200, "application/json", payload)

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} {fmt % args}")


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the OHLC candlestick chart.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--quiet", action="store_true", help="suppress startup progress on stderr")
    args = parser.parse_args(argv)
    progress = ProgressLog(enabled=not args.quiet)
    path = FeatureStore(args.root).candle_path(args.exchange, args.market, args.symbol, args.timeframe)
    progress.log(f"reading candles from {path}")
    store = FeatureStore(args.root)
    candles = store.read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise TrendScanError(f"no candles stored for {args.symbol} {args.timeframe}")
    progress.log(f"loaded {len(candles):,} candles for {args.symbol} {args.timeframe}")
    cache_file = structure_cache_path(store.root, args.exchange, args.market, args.symbol, args.timeframe)
    series = ChartSeries(
        candles,
        symbol=args.symbol,
        timeframe=args.timeframe,
        structure_cache=cache_file,
        progress=progress,
    )
    _Handler.series = series
    server = _Server((args.host, args.port), _Handler)
    shown = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    source = "cache" if series.structure_from_cache else "computed"
    progress.log(f"structure source: {source}")
    for name in ("micro", "intermediate", "major"):
        progress.log(f"{name} swing count: {len(series._swings_by_scale[name]):,}")
    progress.log(f"listening on http://{shown}:{args.port}")
    print(f"http://{shown}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
