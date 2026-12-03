// DOM part of the labeler. The box edits that tests cover are in boxes.js.
import { hit, merge, split, remove, add, setStrike, nextOnLine, nextInReading } from "./boxes.js";

const $ = (id) => document.getElementById(id);
const canvas = $("pad"), ctx = canvas.getContext("2d");
const img = new Image();
let pages = [], label = null, selected = -1, dirty = false, splitMode = false, drag = null;

const scale = () => canvas.clientWidth / img.naturalWidth;
const note = (t) => { $("note").textContent = t; };

function draw() {
  if (!img.naturalWidth) return;
  const dpr = window.devicePixelRatio || 1, s = scale();
  canvas.style.height = `${img.naturalHeight * s}px`;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = img.naturalHeight * s * dpr;
  ctx.setTransform(dpr * s, 0, 0, dpr * s, 0, 0);
  ctx.drawImage(img, 0, 0);
  ctx.lineWidth = 2 / s;
  ctx.font = `${15 / s}px sans-serif`;
  label.words.forEach((b, i) => {
    ctx.strokeStyle = b.strike ? "#d12" : "#1a8a3a";
    ctx.lineWidth = (i === selected ? 4 : 2) / s;
    ctx.strokeRect(b.x, b.y, b.w, b.h);
    if (b.strike) { ctx.fillStyle = "#d12"; ctx.fillText(b.strike, b.x, b.y - 3 / s); }
    else if (b.text) { ctx.fillStyle = i === selected ? "#2a5bd7" : "#1a8a3a"; ctx.fillText(b.text, b.x, b.y - 3 / s); }
  });
  if (drag) { ctx.strokeStyle = "#2a5bd7"; ctx.lineWidth = 2 / s; ctx.strokeRect(drag.x, drag.y, drag.w, drag.h); }
}

function change(words) {
  label.words = words; dirty = true; note("Not saved."); draw();
}

function pos(ev) {
  const r = canvas.getBoundingClientRect(), s = scale();
  return { x: (ev.clientX - r.left) / s, y: (ev.clientY - r.top) / s };
}

canvas.addEventListener("mousedown", (ev) => {
  if (!label) return;
  const p = pos(ev), i = hit(label.words, p.x, p.y);
  if (splitMode) {
    splitMode = false;
    if (i >= 0) { change(split(label.words, i, p.x)); select(i); }
    return;
  }
  if (i >= 0) { select(i); return; }
  select(-1);
  drag = { x: p.x, y: p.y, w: 0, h: 0 };
});
canvas.addEventListener("mousemove", (ev) => {
  if (!drag) return;
  const p = pos(ev);
  drag.w = p.x - drag.x; drag.h = p.y - drag.y; draw();
});
window.addEventListener("mouseup", () => {
  if (!drag) return;
  const d = drag; drag = null;
  if (Math.abs(d.w) > 5 && Math.abs(d.h) > 5) { change(add(label.words, d)); select(label.words.length - 1); }
  draw();
});

window.addEventListener("keydown", (ev) => {
  if (!label || ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT") return;
  const k = ev.key.toLowerCase();
  if (k === "s") { splitMode = true; note("Click a box where it must split."); return; }
  if (selected < 0) return;
  if (k === "delete" || k === "backspace") { ev.preventDefault(); change(remove(label.words, selected)); select(-1); }
  else if (k === "m") {
    const j = nextOnLine(label.words, selected);
    if (j >= 0) { change(merge(label.words, selected, j)); select(Math.min(selected, j)); }
  } else if ({ 0: 1, 1: 1, 2: 1, 3: 1 }[k]) {
    change(setStrike(label.words, selected, [null, "single", "double", "scribble"][Number(k)]));
  }
});

$("script").onchange = () => { label.script = $("script").value; dirty = true; note("Not saved."); };
$("checked").onchange = () => { label.checked = $("checked").checked; dirty = true; note("Not saved."); };

async function save() {
  const name = $("page").value;
  const r = await fetch(`api/labels/${encodeURIComponent(name)}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(label) });
  if (!r.ok) { note(`Not saved: ${r.status} ${await r.text()}`); return false; }
  dirty = false;
  pages.find((p) => p.name === name).checked = label.checked;
  fillPages(name);
  note("Saved.");
  return true;
}
$("save").onclick = save;

async function open(name) {
  if (dirty && !confirm("This page has changes that are not saved. Leave it?")) { $("page").value = label.page.replace(/\.png$/, ""); return; }
  label = await (await fetch(`api/labels/${encodeURIComponent(name)}`)).json();
  dirty = false; splitMode = false; select(-1);
  $("script").value = label.script;
  $("checked").checked = label.checked;
  $("page").value = name;
  note(`${label.words.length} boxes.`);
  img.onload = draw;
  img.src = `pages/${encodeURIComponent(name)}.png`;
}
$("page").onchange = () => open($("page").value);
$("next").onclick = () => {
  const i = pages.findIndex((p) => p.name === $("page").value);
  if (i + 1 < pages.length) open(pages[i + 1].name); else note("This is the last page.");
};

function fillPages(current) {
  $("page").innerHTML = "";
  for (const p of pages) $("page").add(new Option(`${p.checked ? "✓ " : ""}${p.name}`, p.name));
  $("page").value = current;
}

window.addEventListener("resize", draw);
window.addEventListener("beforeunload", (ev) => { if (dirty) ev.preventDefault(); });

// A link from the review page (?page=page8&box=12) opens that page with that box selected.
const want = new URLSearchParams(location.search);
fetch("api/pages").then((r) => r.json()).then(async (list) => {
  pages = list;
  if (!pages.length) { note("No pages yet. Run: uv run python -m hw notebook import"); return; }
  const first = pages.find((p) => p.name === want.get("page")) || pages.find((p) => !p.checked) || pages[0];
  fillPages(first.name);
  await open(first.name);
  const box = Number(want.get("box"));
  if (want.has("box") && label.words[box]) {
    await new Promise((ok) => (img.complete && img.naturalWidth ? ok() : img.addEventListener("load", ok, { once: true })));
    select(box);
    const r = canvas.getBoundingClientRect(), b = label.words[box];
    window.scrollTo(0, window.scrollY + r.top + b.y * scale() - window.innerHeight / 3);
    note(`Box #${box} is selected.`);
  }
});

// The review page may have saved this page in another tab: load it again, unless this tab has changes.
window.addEventListener("focus", async () => {
  if (!label || dirty) return;
  const now = await (await fetch(`api/labels/${encodeURIComponent($("page").value)}`)).json();
  if (JSON.stringify(now) === JSON.stringify(label)) return;
  label = now; select(selected < label.words.length ? selected : -1);
  note("Loaded the changes saved on the review page.");
});

// The text field edits the word text of the selected box.
const text = $("text");
function select(i) {
  selected = i;
  text.disabled = i < 0;
  text.value = i >= 0 ? label.words[i].text || "" : "";
  if (i >= 0) { text.focus(); text.select(); }
  draw();
}
text.addEventListener("input", () => {
  if (selected < 0) return;
  label.words = label.words.map((b, k) => (k === selected ? { ...b, text: text.value.trim() } : b));
  dirty = true; note("Not saved."); draw();
});
text.addEventListener("keydown", (ev) => {
  ev.stopPropagation();  // letters typed here are not box commands
  if (ev.key === "Enter") { ev.preventDefault(); const j = nextInReading(label.words, selected); if (j >= 0) select(j); else note("Last word."); }
  else if (ev.key === "Escape") text.blur();
});
