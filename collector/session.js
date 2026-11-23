// Pure session logic for the iPad collector. No DOM here, so Node can test it.

export function newSession(now, rand) {
  const id = Array.from({ length: 12 }, () => Math.floor(rand() * 16).toString(16)).join("");
  return { version: 1, session_id: id, created: now.toISOString(), device: "ipad", samples: [] };
}

// Only the Apple Pencil writes. A palm or finger on the glass adds nothing.
export function addPoint(stroke, ev, t0, allowMouse = false) {
  if (ev.pointerType !== "pen" && !(allowMouse && ev.pointerType === "mouse")) return false;
  // Rounded values keep each sample about 3x smaller in localStorage.
  const r = (v, d) => Math.round(v * d) / d;
  stroke.push({ x: r(ev.x, 10), y: r(ev.y, 10), t: Math.round(ev.timeStamp - t0), p: r(ev.pressure, 1000) });
  return true;
}

// Safari sometimes drops the Pencil's pointerdown while a palm rests on the glass.
// A pen move with the tip down (buttons bit 1) and no open stroke means that happened.
export function lostPenDown(current, ev, allowMouse = false) {
  const pen = ev.pointerType === "pen" || (allowMouse && ev.pointerType === "mouse");
  return !current && pen && (ev.buttons & 1) === 1;
}

// A palm lifting off the glass must not end the Pencil stroke.
export function endsStroke(activeId, ev) {
  return ev.pointerId === activeId;
}

// Returns false when the storage is full, so the page can stop and ask for a Save.
export function saveToStore(storage, session) {
  try { storage.setItem("hw-session", toStorage(session)); return true; } catch { return false; }
}

export function finishSample(session, prompt, strokes, canvas, linePitch, linesY) {
  if (!strokes.length || strokes.every((s) => !s.length)) throw new Error("empty sample");
  session.samples.push({
    prompt_id: prompt.id, text: prompt.text, script: prompt.script, kind: prompt.kind,
    canvas, line_pitch: linePitch, lines_y: linesY, strokes: strokes.filter((s) => s.length),
  });
  return session;
}

export function toStorage(session) {
  return JSON.stringify(session);
}

export function fromStorage(s) {
  if (!s) return null;
  try { return JSON.parse(s); } catch { return null; }
}
