// Pure word-box edits for the labeler. No DOM here, so Node can test it.
// Each function returns a new array and does not change its input.

export const STRIKES = [null, "single", "double", "scribble"];

const right = (b) => b.x + b.w;
const bottom = (b) => b.y + b.h;

export function hit(words, x, y) {
  for (let i = words.length - 1; i >= 0; i--) {
    const b = words[i];
    if (x >= b.x && x <= right(b) && y >= b.y && y <= bottom(b)) return i;
  }
  return -1;
}

export function merge(words, i, j) {
  const [a, b] = [words[i], words[j]];
  const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
  const box = { x, y, w: Math.max(right(a), right(b)) - x, h: Math.max(bottom(a), bottom(b)) - y, strike: a.strike };
  const text = [a, b].sort((p, q) => p.x - q.x).map((w) => w.text || "").filter(Boolean).join(" ");
  if (text) box.text = text;
  const out = words.filter((_, k) => k !== i && k !== j);
  out.splice(Math.min(i, j), 0, box);
  return out;
}

export function split(words, i, x) {
  const b = words[i];
  x = Math.round(x);
  if (x <= b.x || x >= right(b)) return words;
  const out = [...words];
  // Two words in one box: the first word goes left, the rest right.
  const [first, ...rest] = (b.text || "").split(" ");
  const left = { ...b, w: x - b.x }, rgt = { ...b, x, w: right(b) - x };
  if (b.text !== undefined) { left.text = first; rgt.text = rest.join(" "); }
  out.splice(i, 1, left, rgt);
  return out;
}

export function remove(words, i) {
  return words.filter((_, k) => k !== i);
}

// A box drawn by a drag can have a negative width or height.
export function add(words, box) {
  const x = Math.round(Math.min(box.x, box.x + box.w)), y = Math.round(Math.min(box.y, box.y + box.h));
  return [...words, { x, y, w: Math.round(Math.abs(box.w)), h: Math.round(Math.abs(box.h)), strike: null }];
}

export function setStrike(words, i, kind) {
  if (!STRIKES.includes(kind)) throw new Error(`unknown strike ${kind}`);
  return words.map((b, k) => (k === i ? { ...b, strike: kind } : b));
}

// The nearest box to the right that shares some rows with box i, or -1.
export function nextOnLine(words, i) {
  const a = words[i];
  let best = -1;
  words.forEach((b, k) => {
    const sameLine = b.y < bottom(a) && bottom(b) > a.y;
    if (k !== i && sameLine && b.x > a.x && (best < 0 || b.x < words[best].x)) best = k;
  });
  return best;
}

// The next box in reading order: right on the same line, else the leftmost box of the next line. -1 at the end.
export function nextInReading(words, i) {
  const j = nextOnLine(words, i);
  if (j >= 0) return j;
  const a = words[i];
  let best = -1;
  words.forEach((b, k) => {
    if (b.y >= bottom(a) - a.h / 2 && (best < 0 || b.y < words[best].y - words[best].h / 2
        || (Math.abs(b.y - words[best].y) <= words[best].h / 2 && b.x < words[best].x))) best = k;
  });
  return best;
}

// Box indexes in reading order: by the ruled line nearest each box bottom, then left to right.
export function readingOrder(words, ruledYs) {
  const line = (b) => ruledYs.reduce((best, y, k) => (Math.abs(y - bottom(b)) < Math.abs(ruledYs[best] - bottom(b)) ? k : best), 0);
  return words.map((b, i) => [line(b), b.x, i]).sort((p, q) => p[0] - q[0] || p[1] - q[1]).map((t) => t[2]);
}
