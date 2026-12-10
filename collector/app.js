// DOM part of the collector. The logic that tests cover is in session.js.
import { newSession, addPoint, finishSample, toStorage, fromStorage, saveToStore, endsStroke, lostPenDown } from "./session.js";

const $ = (id) => document.getElementById(id);
const canvas = $("pad"), ctx = canvas.getContext("2d");
const allowMouse = new URLSearchParams(location.search).has("mouse");

let ls = null;
try { ls = window.localStorage; } catch {}
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
};

let prompts = [];
let index = Number(store.get("hw-index") || 0);
let pitch = Number(store.get("hw-pitch") || 80);
// Pen width only changes how the ink looks on screen; samples store points, not widths. The owner chose 1.75 (2026-12-10).
const PEN = 1.75;
let session = fromStorage(store.get("hw-session")) || newSession(new Date(), Math.random);
let strokes = [], current = null, t0 = null, activeId = null;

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
  ctx.lineWidth = PEN * (1 + 2.5 * (b.p || 0.5));
  ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
}

function show() {
  const p = prompts[index];
  $("counter").textContent = `${Math.min(index + 1, prompts.length)} / ${prompts.length}`;
  $("prompt").textContent = p ? p.text : "All prompts done. Press Save session.";
  $("script").textContent = p ? `${p.script} · ${p.kind}` : "";
  $("pitch").textContent = `${pitch}px`;
  strokes = []; t0 = null;
  draw();
}

function point(ev) {
  const r = canvas.getBoundingClientRect();
  const pressure = ev.pointerType === "mouse" ? 0.5 : ev.pressure;
  return { pointerType: ev.pointerType, x: ev.clientX - r.left, y: ev.clientY - r.top, timeStamp: ev.timeStamp, pressure };
}

function startStroke(ev) {
  const t = t0 ?? ev.timeStamp;
  const s = [];
  if (!addPoint(s, point(ev), t, allowMouse)) return;
  t0 = t;
  current = s; strokes.push(s); activeId = ev.pointerId;
  try { canvas.setPointerCapture(ev.pointerId); } catch {}
}
canvas.addEventListener("pointerdown", startStroke);
canvas.addEventListener("pointermove", (ev) => {
  if (lostPenDown(current, ev, allowMouse)) startStroke(ev);
  if (!current) return;
  const evs = ev.getCoalescedEvents ? ev.getCoalescedEvents() : [ev];
  for (const e of (evs.length ? evs : [ev])) {
    const before = current.length;
    if (addPoint(current, point(e), t0, allowMouse) && before) segment(current[before - 1], current[before]);
  }
});
// A resting palm starts Safari's long-press and double-tap handling, which can swallow the next Pencil down.
for (const type of ["touchstart", "touchmove"]) {
  document.addEventListener(type, (ev) => { if (!ev.target.closest("button")) ev.preventDefault(); }, { passive: false });
}
const end = (ev) => { if (endsStroke(activeId, ev)) current = null; };
canvas.addEventListener("pointerup", end);
canvas.addEventListener("pointercancel", end);

function advance() {
  index++;
  store.set("hw-index", String(index));
  show();
}

$("next").onclick = () => {
  const p = prompts[index];
  if (!p) return;
  try {
    finishSample(session, p, strokes, { w: canvas.clientWidth, h: canvas.clientHeight }, pitch, linesY());
  } catch { $("note").textContent = "Write the prompt first, or press Skip."; return; }
  if (ls && !saveToStore(ls, session)) {
    session.samples.pop();
    $("note").textContent = "Storage is full. Press Save session, then start a new session. This sample is still on the screen.";
    return;
  }
  $("note").textContent = `${session.samples.length} samples in this session (not saved to a file yet)` + (ls ? "." : ". Autosave is off in this browser.");
  advance();
};
$("redo").onclick = show;
$("skip").onclick = advance;
$("save").onclick = () => {
  const blob = new Blob([JSON.stringify(session)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `hw-session-${session.session_id}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  const n = session.samples.length;
  // A new session after each confirmed Save keeps localStorage small.
  if (n && confirm(`Did the file with ${n} samples download? Press OK to start a new session.`)) {
    session = newSession(new Date(), Math.random);
    store.set("hw-session", toStorage(session));
    $("note").textContent = `Saved ${n} samples. Send the file to the Mac with AirDrop or Gmail.`;
  }
};
$("send").onclick = async () => {
  const n = session.samples.length;
  if (!n) { $("note").textContent = "No samples to send yet."; return; }
  $("note").textContent = `Sending ${n} samples…`;
  try {
    const r = await fetch("upload", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(session) });
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  } catch (e) {
    $("note").textContent = `Send failed (${e.message}). Is the Mac server on? Your samples are still here. You can use Save session instead.`;
    return;
  }
  // The Mac has the file now, so start a new session to keep localStorage small.
  session = newSession(new Date(), Math.random);
  store.set("hw-session", toStorage(session));
  $("note").textContent = `Sent ${n} samples to the Mac.`;
  // The Mac reordered the list for what is still missing, so load it.
  loadPrompts().catch(() => {});
};
const setPitch =(d) => { pitch = Math.max(40, pitch + d); store.set("hw-pitch", String(pitch)); show(); };
$("pitchDown").onclick = () => setPitch(-4);
$("pitchUp").onclick = () => setPitch(4);
window.addEventListener("resize", draw);

// A different prompt list (new order or new scripts) starts at prompt 1, so the old position does not skip prompts.
function listKey(list) {
  let h = 0;
  for (const ch of list.map((p) => p.id).join()) h = (h * 31 + ch.charCodeAt(0)) | 0;
  return `${list.length}:${h}`;
}
function loadPrompts() {
  return fetch("prompts.json").then((r) => r.json()).then((list) => {
    prompts = list;
    const key = listKey(list);
    if (store.get("hw-list") !== key) { index = 0; store.set("hw-index", "0"); store.set("hw-list", key); }
    show();
  });
}
loadPrompts().then(() => {
  if (session.samples.length) $("note").textContent = `Restored an unsaved session with ${session.samples.length} samples.`;
}).catch(() => { $("prompt").textContent = "prompts.json not found. Run: python -m hw prompts"; });
