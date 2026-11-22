// DOM part of the collector. The logic that tests cover is in session.js.
import { newSession, addPoint, finishSample, toStorage, fromStorage } from "./session.js";

const $ = (id) => document.getElementById(id);
const canvas = $("pad"), ctx = canvas.getContext("2d");
const allowMouse = new URLSearchParams(location.search).has("mouse");

const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
};

let prompts = [];
let index = Number(store.get("hw-index") || 0);
let pitch = Number(store.get("hw-pitch") || 80);
let session = fromStorage(store.get("hw-session")) || newSession(new Date(), Math.random);
let strokes = [], current = null, t0 = null;

function linesY() {
  const ys = [];
  for (let y = pitch; y < canvas.clientHeight; y += pitch) ys.push(y);
  return ys;
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--line");
  ctx.lineWidth = 1;
  for (const y of linesY()) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.clientWidth, y); ctx.stroke(); }
  ctx.strokeStyle = "#1b1b1f";
  ctx.lineCap = ctx.lineJoin = "round";
  for (const s of strokes) for (let i = 1; i < s.length; i++) segment(s[i - 1], s[i]);
}

function segment(a, b) {
  ctx.lineWidth = 1 + 2.5 * (b.p || 0.5);
  ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
}

function show() {
  const p = prompts[index];
  $("counter").textContent = `${Math.min(index + 1, prompts.length)} / ${prompts.length}`;
  $("prompt").textContent = p ? p.text : "All prompts done. Press Save session.";
  $("script").textContent = p ? `${p.script} · ${p.kind}` : "";
  $("pitch").textContent = `${pitch}px`;
  strokes = [];
  draw();
}

function point(ev) {
  const r = canvas.getBoundingClientRect();
  const pressure = ev.pointerType === "mouse" ? 0.5 : ev.pressure;
  return { pointerType: ev.pointerType, x: ev.clientX - r.left, y: ev.clientY - r.top, timeStamp: ev.timeStamp, pressure };
}

canvas.addEventListener("pointerdown", (ev) => {
  const t = t0 ?? ev.timeStamp;
  const s = [];
  if (!addPoint(s, point(ev), t, allowMouse)) return;
  t0 = t;
  current = s; strokes.push(s);
  canvas.setPointerCapture(ev.pointerId);
});
canvas.addEventListener("pointermove", (ev) => {
  if (!current) return;
  const evs = ev.getCoalescedEvents ? ev.getCoalescedEvents() : [ev];
  for (const e of (evs.length ? evs : [ev])) {
    const before = current.length;
    if (addPoint(current, point(e), t0, allowMouse) && before) segment(current[before - 1], current[before]);
  }
});
const end = () => { current = null; };
canvas.addEventListener("pointerup", end);
canvas.addEventListener("pointercancel", end);

function advance() {
  index++; t0 = null;
  store.set("hw-index", String(index));
  show();
}

$("next").onclick = () => {
  const p = prompts[index];
  if (!p) return;
  try {
    finishSample(session, p, strokes, { w: canvas.clientWidth, h: canvas.clientHeight }, pitch, linesY());
  } catch { $("note").textContent = "Write the prompt first, or press Skip."; return; }
  store.set("hw-session", toStorage(session));
  $("note").textContent = `${session.samples.length} samples in this session (not saved to a file yet).`;
  advance();
};
$("redo").onclick = () => { t0 = null; show(); };
$("skip").onclick = advance;
$("save").onclick = () => {
  const blob = new Blob([JSON.stringify(session)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `hw-session-${session.session_id}.json`;
  a.click();
  $("note").textContent = `Saved ${session.samples.length} samples. Send the file to the Mac with AirDrop or Gmail.`;
};
const setPitch = (d) => { pitch = Math.max(40, pitch + d); store.set("hw-pitch", String(pitch)); show(); };
$("pitchDown").onclick = () => setPitch(-4);
$("pitchUp").onclick = () => setPitch(4);
window.addEventListener("resize", draw);

fetch("prompts.json").then((r) => r.json()).then((list) => {
  prompts = list;
  if (session.samples.length) $("note").textContent = `Restored an unsaved session with ${session.samples.length} samples.`;
  show();
}).catch(() => { $("prompt").textContent = "prompts.json not found. Run: python -m hw prompts"; });
