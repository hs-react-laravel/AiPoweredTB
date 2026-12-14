"""Serve an OHLC bar chart with the route and trend call for each bar.

Run from the repository root:

    python serve.py

The page draws stored candles in the TradingView candlestick style. Each bar
carries the strategy route at that close: regime, family, and side. Clicking a
bar shows that route and the scanner's direction. Scoring a window keeps a
warmup prefix so the seeded moving averages and the regime filter match a
score that started earlier in the series.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from data.availability import format_utc
from data.errors import DataError
from feature_store import FeatureStore
from ml.regime_detector import RegimeDetector
from ml.strategy_selector import StrategySelector
from ml.trend_scanner import TrendScanError, TrendScanner

# Seeded EMAs need a long prefix, and the rolling z-score needs a full window
# after those averages have converged. Bars before this warmup are not served
# from a sliced score.
WARMUP_BARS = 3000
CACHE_MARGIN = 4000
DEFAULT_LIMIT = 1400
MIN_LIMIT = 50
MAX_LIMIT = 2500
_OHLC = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
_DIRECTIONS = frozenset({"bearish", "neutral", "bullish"})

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
    display: grid;
    grid-template-columns: minmax(0, 1fr) 320px;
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
  .hint, #range { margin: 4px 0 0; color: var(--muted); font-size: 12px; }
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
  aside {
    border-left: 1px solid var(--line);
    background: var(--panel);
    padding: 22px 20px;
    overflow: auto;
  }
  .kicker { margin: 0; color: var(--muted); font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }
  #when { margin: 10px 0 0; color: var(--muted); font-variant-numeric: tabular-nums; }
  #direction { margin: 8px 0 0; font-size: 32px; font-weight: 680; letter-spacing: 0.02em; }
  #direction[data-direction="bullish"] { color: var(--bull); }
  #direction[data-direction="bearish"] { color: var(--bear); }
  #direction[data-direction="neutral"] { color: var(--neutral); }
  #direction[data-direction="none"] { color: var(--muted); }
  #family { margin: 8px 0 0; font-size: 32px; font-weight: 680; letter-spacing: 0.02em; }
  #family[data-family="trend"] { color: var(--trend); }
  #family[data-family="reversion"] { color: var(--reversion); }
  #family[data-family="flat"] { color: var(--flat); }
  #family[data-family="none"] { color: var(--muted); }
  .route-meta { margin: 4px 0 0; color: var(--muted); font-variant-numeric: tabular-nums; }
  .section { margin-top: 22px; }
  #strength { margin: 4px 0 18px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .prob { display: grid; grid-template-columns: 72px 1fr 52px; gap: 8px; align-items: center; margin: 7px 0; }
  .prob .track { height: 8px; background: #2a3140; border-radius: 99px; overflow: hidden; }
  .prob .fill { display: block; height: 100%; width: 0; border-radius: 99px; }
  .prob.bearish .fill { background: var(--bear); }
  .prob.neutral .fill { background: #8b95a8; }
  .prob.bullish .fill { background: var(--bull); }
  .prob.active { font-weight: 650; }
  .prob .num { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }
  .prob.active .num { color: var(--text); }
  dl { display: grid; grid-template-columns: 64px 1fr; gap: 6px 10px; margin: 22px 0 0; }
  dt { color: var(--muted); }
  dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
  #empty { margin: 18px 0 0; color: var(--muted); }
  @media (max-width: 900px) {
    body { overflow: auto; }
    .layout { grid-template-columns: 1fr; height: auto; min-height: 100vh; }
    .chart-wrap { height: 68vh; flex: none; }
    aside { border-left: 0; border-top: 1px solid var(--line); }
  }
</style>
</head>
<body>
<div class="layout">
  <main>
    <header>
      <div>
        <h1>__SYMBOL__ <span>__TIMEFRAME__</span></h1>
        <p class="hint">Drag to pan, scroll to zoom, click a bar for the route.</p>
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
  <aside aria-live="polite">
    <p class="kicker">Route</p>
    <p id="empty">Loading bars…</p>
    <div id="card" hidden>
      <p id="when"></p>
      <p id="family" data-family="none">—</p>
      <p id="regime-line" class="route-meta"></p>
      <p id="routes" class="route-meta"></p>
      <dl>
        <dt>Confidence</dt><dd id="confidence">—</dd>
        <dt>Uncertainty</dt><dd id="uncertainty">—</dd>
      </dl>
      <p class="kicker section">Direction</p>
      <p id="direction" data-direction="none">—</p>
      <p id="strength"></p>
      <div id="probs"></div>
      <dl>
        <dt>Open</dt><dd id="open">—</dd>
        <dt>High</dt><dd id="high">—</dd>
        <dt>Low</dt><dd id="low">—</dd>
        <dt>Close</dt><dd id="close">—</dd>
      </dl>
    </div>
  </aside>
</div>
<script>
const PAD = { l: 16, r: 78, t: 50, b: 36 };
const MAX_LIMIT = 2500;
const UP = "#089981";
const DOWN = "#f23645";
const DIR = { bullish: "#089981", bearish: "#f23645", neutral: "#b2b5be" };
const ROUTE = { trend: "#6ea8fe", reversion: "#f5a524", flat: "#b2b5be" };
const PROBS = [
  ["bearish", "Bearish", "p_bearish"],
  ["neutral", "Neutral", "p_neutral"],
  ["bullish", "Bullish", "p_bullish"],
];

const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");
const emptyEl = document.getElementById("empty");
const cardEl = document.getElementById("card");
const state = {
  bars: [],
  start: 0,
  total: 0,
  anchor: 0,
  px: 8,
  selected: null,
  hover: null,
  drawn: [],
  loading: false,
  pending: false,
  token: 0,
  drag: null,
  suppressClick: false,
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

function formatStrength(value) {
  if (value == null || Number.isNaN(value)) return "—";
  const sign = value > 0 ? "+" : "";
  return sign + Number(value).toFixed(3);
}

function cap(value) {
  if (!value) return "";
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function showPrediction(bar) {
  emptyEl.hidden = true;
  cardEl.hidden = false;
  document.getElementById("when").textContent = bar.time.replace("T", " ").replace("Z", " UTC");
  const family = document.getElementById("family");
  family.dataset.family = bar.family || "none";
  family.textContent = bar.family ? cap(bar.family) : "Not ready";
  const regimeLine = bar.regime ? cap(bar.regime) : "Regime not ready";
  const side = bar.family && bar.family !== "flat" && bar.side ? " · " + cap(bar.side) : "";
  const fallback = bar.fallback ? " · fallback" : "";
  document.getElementById("regime-line").textContent = regimeLine + side + fallback;
  document.getElementById("routes").textContent =
    "fixed " + (bar.fixed_family || "—") + "  ·  learned " + (bar.learned_family || "—");
  document.getElementById("confidence").textContent = bar.confidence == null ? "—" : (bar.confidence * 100).toFixed(1) + "%";
  document.getElementById("uncertainty").textContent = bar.uncertainty == null ? "—" : Number(bar.uncertainty).toFixed(3);
  const name = bar.direction;
  const heading = document.getElementById("direction");
  heading.dataset.direction = name || "none";
  heading.textContent = name ? name.charAt(0).toUpperCase() + name.slice(1) : "Not ready";
  document.getElementById("strength").textContent = name
    ? "strength " + formatStrength(bar.strength)
    : "This bar does not have a complete feature row.";
  document.getElementById("probs").innerHTML = PROBS.map(([key, label, field]) => {
    const value = bar[field];
    const pct = value == null ? 0 : Math.max(0, value) * 100;
    const shown = value == null ? "—" : pct.toFixed(1) + "%";
    const active = name === key ? " active" : "";
    return '<div class="prob ' + key + active + '"><span>' + label + '</span><span class="track"><span class="fill" style="width:' + pct.toFixed(1) + '%"></span></span><span class="num">' + shown + "</span></div>";
  }).join("");
  for (const key of ["open", "high", "low", "close"]) {
    document.getElementById(key).textContent = formatPrice(bar[key]);
  }
}

function barAt(globalIndex) {
  const local = globalIndex - state.start;
  if (local < 0 || local >= state.bars.length) return null;
  return state.bars[local];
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

  let low = Infinity;
  let high = -Infinity;
  for (const bar of view) {
    if (bar.low < low) low = bar.low;
    if (bar.high > high) high = bar.high;
  }
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.002 || 1;
  const y0 = low - pad;
  const y1 = high + pad;
  const plotTop = PAD.t;
  const plotBottom = h - PAD.b;
  const plotH = Math.max(1, plotBottom - plotTop);
  const yOf = (price) => plotTop + (1 - (price - y0) / (y1 - y0)) * plotH;
  const xOf = (i) => PAD.l + i * state.px + state.px / 2;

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

  const selected = state.selected;
  view.forEach((bar, i) => {
    const x = xOf(i);
    const chosen = bar.index === selected;
    const up = bar.close >= bar.open;
    const color = up ? UP : DOWN;
    const yHigh = yOf(bar.high);
    const yLow = yOf(bar.low);
    const top = Math.round(Math.min(yOf(bar.open), yOf(bar.close)));
    const bodyH = Math.max(1, Math.abs(Math.round(yOf(bar.close)) - Math.round(yOf(bar.open))));
    const bodyW = Math.max(1, Math.min(state.px - 2, Math.round(state.px * 0.72)));
    const left = Math.round(x - bodyW / 2);
    const wickX = Math.round(x) + 0.5;
    if (chosen) {
      ctx.strokeStyle = "rgba(209,212,220,0.18)";
      ctx.lineWidth = state.px;
      ctx.beginPath();
      ctx.moveTo(wickX, plotTop);
      ctx.lineTo(wickX, plotBottom);
      ctx.stroke();
    }
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(wickX, Math.round(yHigh));
    ctx.lineTo(wickX, Math.round(yLow));
    ctx.stroke();
    ctx.fillRect(left, top, bodyW, bodyH);
    if (chosen) {
      ctx.strokeStyle = DIR[bar.direction] || "#d1d4dc";
      ctx.strokeRect(left - 1.5, top - 1.5, bodyW + 2, bodyH + 2);
    }
    drawMark(wickX, plotBottom + 12, bar.family, bar.side, chosen);
  });

  const chosen = view.find((bar) => bar.index === selected);
  if (chosen) {
    const label = chosen.direction ? chosen.direction.charAt(0).toUpperCase() + chosen.direction.slice(1) : "Not ready";
    const color = DIR[chosen.direction] || "#e7edf5";
    ctx.font = "600 12px Segoe UI";
    const textW = ctx.measureText(label).width;
    const boxW = textW + 14;
    const boxH = 20;
    let left = xOf(view.indexOf(chosen)) - boxW / 2;
    left = Math.max(PAD.l, Math.min(w - PAD.r - boxW, left));
    const top = 2;
    ctx.fillStyle = "#1c2230";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(left, top, boxW, boxH, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "left";
    ctx.fillText(label, left + 7, top + 14);
    const routeLabel = chosen.family
      ? (chosen.regime ? cap(chosen.regime) + " · " + cap(chosen.family) : cap(chosen.family))
      : "Route not ready";
    const routeColor = ROUTE[chosen.family] || "#e7edf5";
    drawBadge(routeLabel, routeColor, xOf(view.indexOf(chosen)), 24, w);
  }

  if (state.hover != null && state.hover >= 0 && state.hover < view.length && view[state.hover].index !== selected) {
    const x = xOf(state.hover);
    ctx.strokeStyle = "rgba(231,237,245,0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, plotTop);
    ctx.lineTo(x, plotBottom);
    ctx.stroke();
  }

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
  document.getElementById("range").textContent = first + " – " + last + " UTC  ·  " + view.length + " bars";
}

function drawBadge(label, color, center, top, width) {
  ctx.font = "600 12px Segoe UI";
  const textW = ctx.measureText(label).width;
  const boxW = textW + 14;
  const boxH = 20;
  let left = center - boxW / 2;
  left = Math.max(PAD.l, Math.min(width - PAD.r - boxW, left));
  ctx.fillStyle = "#1c2230";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(left, top, boxW, boxH, 4);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.textAlign = "left";
  ctx.fillText(label, left + 7, top + 14);
}

function drawMark(x, y, family, side, chosen) {
  if (!family) return;
  const color = ROUTE[family] || "#8b95a8";
  const scale = chosen ? 1.4 : 1;
  ctx.fillStyle = color;
  if (family === "flat" || !side) {
    const size = 3.5 * scale;
    ctx.fillRect(x - size / 2, y - size / 2, size, size);
    return;
  }
  const height = 4.5 * scale;
  const half = 3.2 * scale;
  ctx.beginPath();
  if (side === "long") {
    ctx.moveTo(x, y - height);
    ctx.lineTo(x + half, y + height * 0.65);
    ctx.lineTo(x - half, y + height * 0.65);
  } else {
    ctx.moveTo(x, y + height);
    ctx.lineTo(x + half, y - height * 0.65);
    ctx.lineTo(x - half, y - height * 0.65);
  }
  ctx.closePath();
  ctx.fill();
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
    const selected = state.selected == null ? null : barAt(state.selected);
    if (selected) showPrediction(selected);
  } catch (error) {
    emptyEl.hidden = false;
    cardEl.hidden = true;
    emptyEl.textContent = error.message;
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
  state.drag = { x: event.offsetX, anchor: state.anchor, moved: false };
});

canvas.addEventListener("pointermove", (event) => {
  const index = localIndex(event.offsetX);
  if (index !== state.hover) {
    state.hover = index;
    if (!state.drag) draw();
  }
  if (!state.drag) return;
  const delta = event.offsetX - state.drag.x;
  if (Math.abs(delta) > 3) state.drag.moved = true;
  state.anchor = state.drag.anchor - Math.round(delta / state.px);
  settleEdges();
  draw();
  if (state.drag.moved) ensureLoaded();
});

canvas.addEventListener("pointerup", (event) => {
  state.suppressClick = Boolean(state.drag && state.drag.moved);
  state.drag = null;
  ensureLoaded();
  canvas.releasePointerCapture(event.pointerId);
});

canvas.addEventListener("pointerleave", () => {
  if (state.drag) return;
  state.hover = null;
  draw();
});

canvas.addEventListener("click", (event) => {
  if (state.suppressClick) {
    state.suppressClick = false;
    return;
  }
  const index = localIndex(event.offsetX);
  if (index == null) return;
  const bar = state.drawn[index];
  state.selected = bar.index;
  showPrediction(bar);
  draw();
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

window.addEventListener("keydown", (event) => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  if (!state.drawn.length) return;
  event.preventDefault();
  const step = event.key === "ArrowLeft" ? -1 : 1;
  let index = state.selected;
  if (index == null) index = state.drawn[state.drawn.length - 1].index;
  else index = Math.max(0, Math.min(state.total - 1, index + step));
  state.selected = index;
  const visible = visibleCount();
  const local = index - state.start - viewAnchor();
  if (local < 2 || local > visible - 3) state.anchor = index - state.start - Math.floor(visible / 2);
  settleEdges();
  draw();
  const bar = barAt(index);
  if (bar) showPrediction(bar);
  ensureLoaded();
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
    emptyEl.textContent = "Click a bar to see the route at that close.";
  } catch (error) {
    emptyEl.textContent = error.message;
  }
}

boot();
</script>
</body>
</html>
"""


class ChartSeries:
    """Candles plus the route and trend score for the chart window."""

    def __init__(
        self,
        candles: pd.DataFrame,
        scanner: TrendScanner,
        detector: RegimeDetector,
        selector: StrategySelector,
        *,
        symbol: str,
        timeframe: str,
    ) -> None:
        missing = [name for name in _OHLC if name not in candles.columns]
        if missing:
            raise TrendScanError(f"candles are missing {', '.join(missing)}")
        frame = candles.loc[:, list(_OHLC)].sort_values(["open_time_ms", "available_at_ms"], kind="mergesort")
        self.candles = frame.drop_duplicates("open_time_ms", keep="last").reset_index(drop=True)
        if self.candles.empty:
            raise TrendScanError(f"no candles stored for {symbol} {timeframe}")
        if len(selector.state_names) != detector.selected_states:
            raise TrendScanError("the strategy router and the regime model do not have the same states")
        self.scanner = scanner
        self.detector = detector
        self.selector = selector
        self.symbol = symbol
        self.timeframe = timeframe
        self._lock = threading.Lock()
        self._origin = 0
        self._valid_from = 0
        self._valid_to = 0
        self._scores: pd.DataFrame | None = None
        self._routes: pd.DataFrame | None = None

    def window(self, *, end: int | None, limit: int) -> dict:
        """Bars ``[start, end)`` with the route and direction on each ready row."""

        with self._lock:
            total = len(self.candles)
            size = min(MAX_LIMIT, max(MIN_LIMIT, int(limit)))
            stop = total if end is None else min(total, max(0, int(end)))
            start = max(0, stop - size)
            bars = [] if start == stop else self._rows(start, stop)
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "total": total,
            "start": start,
            "end": stop,
            "bars": bars,
        }

    def _rows(self, start: int, stop: int) -> list[dict]:
        self._ensure(start, stop)
        if self._scores is None or self._routes is None:
            raise TrendScanError("predictions are not aligned with the candle window")
        local_start = start - self._origin
        width = stop - start
        scores = self._scores.iloc[local_start : local_start + width]
        routes = self._routes.iloc[local_start : local_start + width]
        candles = self.candles.iloc[start:stop]
        times = candles["open_time_ms"].to_numpy(dtype=np.int64)
        opens = candles["open"].to_numpy(dtype=np.float64)
        highs = candles["high"].to_numpy(dtype=np.float64)
        lows = candles["low"].to_numpy(dtype=np.float64)
        closes = candles["close"].to_numpy(dtype=np.float64)
        names = scores["trend_name"].to_numpy()
        trends = scores["trend"].to_numpy(dtype=np.float64)
        strength = scores["strength"].to_numpy(dtype=np.float64)
        bearish = scores["p_bearish"].to_numpy(dtype=np.float64)
        neutral = scores["p_neutral"].to_numpy(dtype=np.float64)
        bullish = scores["p_bullish"].to_numpy(dtype=np.float64)
        regime = routes["regime"].to_numpy(dtype=object)
        family = routes["family"].to_numpy(dtype=object)
        side = routes["side"].to_numpy(dtype=object)
        fixed_family = routes["fixed_family"].to_numpy(dtype=object)
        learned_family = routes["learned_family"].to_numpy(dtype=object)
        confidence = routes["confidence"].to_numpy(dtype=np.float64)
        uncertainty = routes["uncertainty"].to_numpy(dtype=np.float64)
        fallback = routes["fallback"].to_numpy(dtype=bool)
        rows = []
        for offset in range(stop - start):
            rows.append(
                {
                    "index": start + offset,
                    "time": format_utc(int(times[offset])),
                    "open": round(float(opens[offset]), 8),
                    "high": round(float(highs[offset]), 8),
                    "low": round(float(lows[offset]), 8),
                    "close": round(float(closes[offset]), 8),
                    "regime": _text(regime[offset]),
                    "family": _text(family[offset]),
                    "side": _text(side[offset]),
                    "fixed_family": _text(fixed_family[offset]),
                    "learned_family": _text(learned_family[offset]),
                    "confidence": _rounded(confidence[offset], 6),
                    "uncertainty": _rounded(uncertainty[offset], 6),
                    "fallback": bool(fallback[offset]) and _text(family[offset]) is not None,
                    "direction": _direction(names[offset], trends[offset]),
                    "strength": _rounded(strength[offset], 6),
                    "p_bearish": _rounded(bearish[offset], 6),
                    "p_neutral": _rounded(neutral[offset], 6),
                    "p_bullish": _rounded(bullish[offset], 6),
                }
            )
        return rows

    def _ensure(self, start: int, stop: int) -> None:
        if self._scores is not None and self._routes is not None and start >= self._valid_from and stop <= self._valid_to:
            return
        total = len(self.candles)
        origin = max(0, start - CACHE_MARGIN - WARMUP_BARS)
        end = min(total, stop + CACHE_MARGIN)
        chunk = self.candles.iloc[origin:end]
        scores = self.scanner.predict(chunk)
        regime = self.detector.predict(chunk)
        routes = self.selector.route(regime, scores)
        _require_alignment(chunk, scores, regime, routes)
        self._origin = origin
        self._scores = scores.reset_index(drop=True)
        self._routes = routes.reset_index(drop=True)
        self._valid_from = 0 if origin == 0 else origin + WARMUP_BARS
        self._valid_to = end
        if start < self._valid_from or stop > self._valid_to:
            raise TrendScanError("the chart window is outside the scored warmup")


def _require_alignment(*frames: pd.DataFrame) -> None:
    times = [frame["open_time_ms"].to_numpy(dtype=np.int64) for frame in frames]
    if any(len(stamp) != len(times[0]) or not np.array_equal(stamp, times[0]) for stamp in times[1:]):
        raise TrendScanError("predictions are not aligned with the candle window")


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    return text


def _direction(name: object, trend: object) -> str | None:
    if _rounded(trend, 6) is None:
        return None
    text = str(name).strip().lower()
    if text in _DIRECTIONS:
        return text
    return None


def _rounded(value: object, digits: int) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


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
    parser = argparse.ArgumentParser(description="Serve the route and trend chart.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--model", default="models/trend_scanner")
    parser.add_argument("--regime", default="models/regime_detector")
    parser.add_argument("--selector", default="models/market_intelligence")
    args = parser.parse_args(argv)
    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise TrendScanError(f"no candles stored for {args.symbol} {args.timeframe}")
    series = ChartSeries(
        candles,
        TrendScanner.load(args.model),
        RegimeDetector.load(args.regime),
        StrategySelector.load(args.selector),
        symbol=args.symbol,
        timeframe=args.timeframe,
    )
    _Handler.series = series
    server = _Server((args.host, args.port), _Handler)
    shown = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    print(f"{series.symbol} {series.timeframe}: {len(series.candles)} bars", flush=True)
    print(f"http://{shown}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
