// Word review: every box as a crop with its text, in reading order, to check and fix the texts.
import { readingOrder } from "./boxes.js";

const $ = (id) => document.getElementById(id);
const img = new Image();
let label = null, dirty = false;
const note = (t) => { $("note").textContent = t; };

function tile(i) {
  const b = label.words[i];
  const div = document.createElement("div");
  div.className = "tile" + (b.unsure ? " unsure" : "") + (b.text ? "" : " skip");
  const c = document.createElement("canvas");
  const pad = 8, h = 64, k = h / (b.h + 2 * pad);
  c.width = Math.round((b.w + 2 * pad) * k); c.height = h;
  c.getContext("2d").drawImage(img, b.x - pad, b.y - pad, b.w + 2 * pad, b.h + 2 * pad, 0, 0, c.width, h);
  const input = document.createElement("input");
  input.lang = "hi"; input.value = b.text || ""; input.setAttribute("aria-label", `Word ${i}`);
  input.oninput = () => {
    label.words[i] = { ...label.words[i], text: input.value.trim() };
    delete label.words[i].unsure;
    div.className = "tile" + (input.value.trim() ? "" : " skip");
    dirty = true; note("Not saved.");
  };
  input.onkeydown = (ev) => {
    if (ev.key !== "Enter") return;
    const all = [...document.querySelectorAll(".tile input")];
    const next = all[all.indexOf(input) + 1];
    if (next) { next.focus(); next.select(); }
  };
  const num = document.createElement("small");
  num.textContent = `#${i}`;
  div.append(c, input, num);
  return div;
}

function render() {
  const grid = $("grid");
  grid.innerHTML = "";
  const order = readingOrder(label.words, label.ruled_ys)
    .filter((i) => !label.words[i].strike && (!$("onlyUnsure").checked || label.words[i].unsure));
  for (const i of order) grid.append(tile(i));
  note(`${order.length} words.`);
}

async function open(name) {
  if (dirty && !confirm("This page has changes that are not saved. Leave it?")) { $("page").value = label.page.replace(/\.png$/, ""); return; }
  label = await (await fetch(`api/labels/${encodeURIComponent(name)}`)).json();
  dirty = false;
  img.onload = render;
  img.src = `pages/${encodeURIComponent(name)}.png`;
}

$("save").onclick = async () => {
  const name = $("page").value;
  const r = await fetch(`api/labels/${encodeURIComponent(name)}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(label) });
  if (!r.ok) { note(`Not saved: ${r.status} ${await r.text()}`); return; }
  dirty = false; note("Saved.");
};
$("page").onchange = () => open($("page").value);
$("onlyUnsure").onchange = render;
window.addEventListener("beforeunload", (ev) => { if (dirty) ev.preventDefault(); });

fetch("api/pages").then((r) => r.json()).then(async (pages) => {
  // Only pages that have word texts need a review.
  const withText = [];
  for (const p of pages) {
    const l = await (await fetch(`api/labels/${encodeURIComponent(p.name)}`)).json();
    if (l.words.some((w) => w.text)) withText.push(p.name);
  }
  for (const n of withText) $("page").add(new Option(n, n));
  if (!withText.length) { note("No page has word texts yet."); return; }
  open(withText[0]);
});
