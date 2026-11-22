// Pure session logic for the iPad collector. No DOM here, so Node can test it.

export function newSession(now, rand) {
  const id = Array.from({ length: 12 }, () => Math.floor(rand() * 16).toString(16)).join("");
  return { version: 1, session_id: id, created: now.toISOString(), device: "ipad", samples: [] };
}

// Only the Apple Pencil writes. A palm or finger on the glass adds nothing.
export function addPoint(stroke, ev, t0, allowMouse = false) {
  if (ev.pointerType !== "pen" && !(allowMouse && ev.pointerType === "mouse")) return false;
  stroke.push({ x: ev.x, y: ev.y, t: ev.timeStamp - t0, p: ev.pressure });
  return true;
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
