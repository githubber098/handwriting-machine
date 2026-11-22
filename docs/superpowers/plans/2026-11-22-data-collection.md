# Plan 1 of 6: Data collection — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The owner can write prompts on the iPad, send the session file to the Mac with AirDrop or Gmail, and see a coverage report of letters, pairs, and triplets per script.

**Architecture:** A Python package `hw` holds the text logic: akshara splitting, n-gram counts, prompt selection, session loading, and coverage. A static web page in `collector/` runs in iPad Safari. It records Apple Pencil strokes and downloads a JSON session file. The Mac serves the page with `python -m http.server` on the home Wi-Fi.

**Tech Stack:** Python 3.12, uv, pytest, `regex` (grapheme clusters), plain HTML/JS (no framework), Node `node:test` for the page logic.

**Spec:** `docs/superpowers/specs/2026-11-20-handwriting-model-design.md` (sections 4.1, 5, 5.1, 7 coverage)

**Scope note.** The spec has six subsystems. Each gets its own plan, in this order:
1. Data collection (this plan). The owner can start writing data when it is done.
2. Notebook measurement (spec 4.2).
3. Learned stroke model A (spec 6.1 A).
4. Rendering, page layout, neat mode, strike-outs (spec 6.2–6.6).
5. Piece store and piece-joining (spec 6.1 B, Roman).
6. Indic piece test and blind test (spec 6.1 roll-out, 7).

## Global Constraints

- Free tools only. No paid APIs.
- Runs on an M1 MacBook Air, 8 GB. Python 3.12 through `uv`.
- Scripts: `roman`, `devanagari`, `kannada`. Use exactly these three strings everywhere.
- Session files reach the Mac by AirDrop or Gmail. No upload server.
- Docs and code comments use ASD-STE100 Simplified Technical English.
- Raw iPad pressure is stored, but no code in this plan treats it as thickness.

## Review Focus

1. **Palm or finger touches** while the owner rests a hand on the glass. Expected: only `pointerType === "pen"` creates stroke points. (Task 5 test `ignores non-pen points`.)
2. **Safari reloads the tab mid-session** (memory pressure, accidental swipe). Expected: finished samples are not lost. (Task 5 test `autosave round trip`.)
3. **The same session file is imported twice** (sent by AirDrop and Gmail). Expected: no double count in coverage. (Task 6 test `test_duplicate_session_counted_once`.)
4. **Mixed-script corpus text** (English words inside Hindi Wikipedia). Expected: each word counts only for its own script. (Task 3 test `test_count_ignores_other_script_words`.)
5. **Damaged or hand-edited JSON** (empty strokes, wrong version). Expected: a clear error that names the file and the sample, not a crash deep in coverage. (Task 6 test `test_bad_session_names_file`.)

---

### Task 1: Project setup and akshara units

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `hw/__init__.py`, `hw/units.py`
- Test: `tests/test_units.py`

**Interfaces:**
- Produces:
  - `Script = Literal["roman", "devanagari", "kannada"]`
  - `script_of(ch: str) -> Script | None` — Devanagari block U+0900–U+097F, Kannada block U+0C80–U+0CFF, ASCII letters and digits are `roman`. Other characters return `None`.
  - `units(word: str) -> list[str]` — the units of one word (spec section 5).

- [ ] **Step 1: Set up the project**

Run `git init`. Create `pyproject.toml` with package `hw`, dependency `regex`, dev dependency `pytest`. `.gitignore` holds `.venv/`, `data/sessions/`, `data/corpus/`, `__pycache__/`. Run `uv sync`.

- [ ] **Step 2: Write the failing tests**

```python
from hw.units import units, script_of

def test_roman_letters_and_digits():
    assert units("in2") == ["i", "n", "2"]

def test_devanagari_conjuncts_stay_together():
    assert units("क्षत्रिय") == ["क्ष", "त्रि", "य"]
    assert units("कर्म") == ["क", "र्म"]

def test_kannada_conjuncts_stay_together():
    # The plain grapheme split gives ['ಕ','ನ್','ನ','ಡ']; units must merge after the virama.
    assert units("ಕನ್ನಡ") == ["ಕ", "ನ್ನ", "ಡ"]
    assert units("ಸ್ತ್ರೀ") == ["ಸ್ತ್ರೀ"]
    assert units("ಧರ್ಮ") == ["ಧ", "ರ್ಮ"]

def test_word_final_virama_stays_alone():
    assert units("ಬಸ್") == ["ಬ", "ಸ್"]

def test_zwnj_after_virama_blocks_merge():
    assert units("क्‌ष") == ["क्‌", "ष"]

def test_script_of():
    assert script_of("a") == "roman" and script_of("क") == "devanagari"
    assert script_of("ಕ") == "kannada" and script_of(",") is None
```

- [ ] **Step 3: Run the tests to make sure they fail**

Run: `uv run pytest tests/test_units.py -v` — Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement `units` and `script_of` in `hw/units.py`**

Split with `regex.findall(r"\X", word)`. Then merge a cluster with the next cluster when the cluster ends in a virama (U+094D or U+0CCD) and the next cluster starts with a consonant of the same script. Repeat until no merge is possible.

- [ ] **Step 5: Run the tests to make sure they pass**

Run: `uv run pytest tests/test_units.py -v` — Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: akshara-aware text units"
```

---

### Task 2: Corpus download

**Files:**
- Create: `hw/corpus.py`
- Test: `tests/test_corpus.py`

**Interfaces:**
- Produces:
  - `WIKI = {"roman": "en", "devanagari": "hi", "kannada": "kn"}`
  - `fetch_corpus(script: Script, n_articles: int, get=requests_get) -> str` — plain text of random Wikipedia articles from the MediaWiki API (`action=query&generator=random&grnnamespace=0&prop=extracts&explaintext=1&format=json`, 20 per request). `get(url, params) -> dict` is injectable for tests. Use `urllib.request` for the default; set a generic User-Agent `hw-corpus/0.1`.
  - CLI writes `data/corpus/<script>.txt`.

- [ ] **Step 1: Write the failing test**

```python
from hw.corpus import fetch_corpus

def test_fetch_joins_extracts_and_stops_at_n():
    page = {"query": {"pages": {str(i): {"extract": f"text {i}"} for i in range(20)}}}
    calls = []
    def fake_get(url, params):
        calls.append(url); return page
    text = fetch_corpus("kannada", 30, get=fake_get)
    assert calls[0].startswith("https://kn.wikipedia.org/w/api.php")
    assert len(calls) == 2 and text.count("text") == 30
```

- [ ] **Step 2: Run the test to make sure it fails** — `uv run pytest tests/test_corpus.py -v`, Expected: FAIL.
- [ ] **Step 3: Implement `fetch_corpus` in `hw/corpus.py`.**
- [ ] **Step 4: Run the test to make sure it passes** — Expected: 1 passed.
- [ ] **Step 5: Commit** — `git commit -am "feat: wikipedia corpus download"` (add the new files first).

---

### Task 3: N-gram counts

**Files:**
- Create: `hw/ngrams.py`
- Test: `tests/test_ngrams.py`

**Interfaces:**
- Consumes: `units`, `script_of` (Task 1).
- Produces:
  - `words_of(text: str, script: Script) -> list[str]` — words whose characters all belong to `script` (spaces and punctuation split words).
  - `ngrams(us: list[str], n: int) -> list[tuple[str, ...]]`
  - `count(text: str, script: Script) -> dict[int, Counter[tuple[str, ...]]]` — keys 1, 2, 3. N-grams never cross a word gap.

- [ ] **Step 1: Write the failing tests**

```python
from hw.ngrams import ngrams, count

def test_ngrams_of_inconsistent():
    us = list("incon")
    assert ngrams(us, 2) == [("i","n"),("n","c"),("c","o"),("o","n")]
    assert ("c","o","n") in ngrams(us, 3)

def test_count_does_not_cross_words():
    c = count("ab cd", "roman")
    assert ("b","c") not in c[2] and c[2][("a","b")] == 1

def test_count_ignores_other_script_words():
    c = count("भारत India भारत", "devanagari")
    assert sum(c[1].values()) == 6 and ("I",) not in c[1]  # भा, र, त twice
```

- [ ] **Step 2: Run the tests to make sure they fail.** `uv run pytest tests/test_ngrams.py -v`
- [ ] **Step 3: Implement `words_of`, `ngrams`, `count` in `hw/ngrams.py`.** Roman words are lowercased before counting (shortcut: capitals get their own unit prompts in Task 4, not their own n-grams).
- [ ] **Step 4: Run the tests to make sure they pass.** Expected: 3 passed.
- [ ] **Step 5: Commit** — `git commit -m "feat: n-gram counts per script"`

---

### Task 4: Prompt list

**Files:**
- Create: `hw/prompts.py`
- Test: `tests/test_prompts.py`

**Interfaces:**
- Consumes: `count`, `words_of`, `units`, `ngrams`.
- Produces:
  - `@dataclass Prompt(id: str, text: str, script: Script, kind: Literal["unit","pair","triplet","word","sentence","number","free"])`
  - `build_prompts(text: str, script: Script, top_pairs: int = 300, top_triplets: int = 200, n_words: int = 400, n_sentences: int = 60, seed: int = 0) -> list[Prompt]`
  - `write_prompts(prompts: list[Prompt], path: Path) -> None` — JSON list of dicts, UTF-8, `ensure_ascii=False`.

What `build_prompts` produces, in this order:
1. `unit`: every unit seen at least 5 times in the corpus, plus, for `roman`, a–z and A–Z.
2. `number`: digits 0–9 for every script. For `devanagari` add ०–९, for `kannada` add ೦–೯. Plus 20 random numbers of 2–6 digits (Western digits) and 5 in the native digits.
3. `pair` and `triplet`: the top `top_pairs` and `top_triplets` by count, each written by itself.
4. `word`: greedy selection. Each step picks the corpus word that adds the most not-yet-covered top pairs and triplets per unit of length. Stop at `n_words`.
5. `sentence`: `n_sentences` corpus sentences of 4–12 words, chosen the same greedy way.
6. `free`: 10 prompts with the text "Write anything (free text)". Strike-outs are welcome here.

Prompt ids are `"<script>-<kind>-<index>"`, so ids are stable for the same corpus and seed.

- [ ] **Step 1: Write the failing tests**

```python
from hw.prompts import build_prompts

TEXT = "the cat sat on the mat. the hat is on the cat. " * 20

def test_kinds_and_ids():
    ps = build_prompts(TEXT, "roman", top_pairs=5, top_triplets=3, n_words=4, n_sentences=2)
    kinds = [p.kind for p in ps]
    assert {"unit","number","pair","triplet","word","sentence","free"} <= set(kinds)
    assert len({p.id for p in ps}) == len(ps)

def test_roman_has_capitals_and_digits():
    texts = {p.text for p in build_prompts(TEXT, "roman", n_words=2, n_sentences=1)}
    assert {"A", "z", "7"} <= texts

def test_kannada_has_native_digits():
    ps = build_prompts("ಕನ್ನಡ ನಾಡು " * 30, "kannada", n_words=2, n_sentences=0)
    assert "೭" in {p.text for p in ps if p.kind == "number"}

def test_greedy_word_adds_new_coverage():
    ps = build_prompts(TEXT, "roman", top_pairs=5, top_triplets=3, n_words=2, n_sentences=0)
    words = [p.text for p in ps if p.kind == "word"]
    assert words[0] != words[1]

def test_same_seed_same_output():
    assert build_prompts(TEXT, "roman") == build_prompts(TEXT, "roman")
```

- [ ] **Step 2: Run the tests to make sure they fail.** `uv run pytest tests/test_prompts.py -v`
- [ ] **Step 3: Implement `Prompt`, `build_prompts`, `write_prompts` in `hw/prompts.py`.**
- [ ] **Step 4: Run the tests to make sure they pass.** Expected: 5 passed.
- [ ] **Step 5: Commit** — `git commit -m "feat: coverage-driven prompt list"`

---

### Task 5: iPad collector page

**Files:**
- Create: `collector/index.html`, `collector/session.js`, `collector/app.js`
- Test: `collector/session.test.mjs`

**Interfaces:**
- Consumes: `collector/prompts.json` (written by Task 7's CLI: a JSON list of `Prompt` dicts from all three scripts).
- Produces: the session file `hw-session-<sessionId>.json`:

```json
{
  "version": 1,
  "session_id": "<random 12 hex chars>",
  "created": "<ISO 8601>",
  "device": "ipad",
  "samples": [{
    "prompt_id": "kannada-word-3", "text": "ಕನ್ನಡ", "script": "kannada", "kind": "word",
    "canvas": {"w": 1180, "h": 400}, "line_pitch": 80, "lines_y": [120, 200, 280],
    "strokes": [[{"x": 10.5, "y": 118.2, "t": 0, "p": 0.41}]]
  }]
}
```

`t` is milliseconds since the first point of the sample. `p` is raw `PointerEvent.pressure`. Coordinates are CSS pixels on the canvas.

`session.js` is an ES module with the pure logic, testable in Node:
- `newSession(now: Date, rand: () => number) -> Session`
- `addPoint(stroke: Point[], ev: {pointerType, x, y, timeStamp, pressure}, t0: number) -> boolean` — returns `false` and adds nothing when `pointerType !== "pen"`.
- `finishSample(session, prompt, strokes, canvas, linePitch, linesY) -> Session` — rejects empty `strokes` (throws `Error("empty sample")`).
- `toStorage(session) -> string` and `fromStorage(s: string | null) -> Session | null` — `localStorage` autosave.

`app.js` and `index.html`:
- A canvas with ruled lines. `line_pitch` default is 80 CSS px **(builder's call; the owner sets it to match the notebook on first use, and the page remembers it)**.
- CSS `touch-action: none` on the canvas. Use `pointerdown/move/up` and `getCoalescedEvents()` on move.
- Buttons: **Next** (saves the sample, shows the next prompt), **Redo** (clears the canvas), **Skip**, **Save session** (downloads the session file through a Blob link; the owner then sends it by AirDrop or Gmail).
- After every **Next**, write the session to `localStorage`. On load, restore an unsaved session and say how many samples it has.
- A prompt counter "37 / 1180" and the current script name.
- Show only the next prompt text above the canvas, large. The owner may write over or off the lines; the page does not correct position.

- [ ] **Step 1: Write the failing tests** (`node:test`)

```js
import test from "node:test"; import assert from "node:assert";
import { newSession, addPoint, finishSample, toStorage, fromStorage } from "./session.js";

test("ignores non-pen points", () => {
  const s = [];
  assert.equal(addPoint(s, { pointerType: "touch", x: 1, y: 1, timeStamp: 5, pressure: 0 }, 0), false);
  assert.equal(addPoint(s, { pointerType: "pen", x: 1, y: 2, timeStamp: 5, pressure: 0.3 }, 0), true);
  assert.deepEqual(s, [{ x: 1, y: 2, t: 5, p: 0.3 }]);
});

test("empty sample is rejected", () => {
  assert.throws(() => finishSample(newSession(new Date(0), () => 0.5), {}, [], {w:1,h:1}, 80, []), /empty sample/);
});

test("autosave round trip", () => {
  const s = newSession(new Date(0), () => 0.5);
  assert.deepEqual(fromStorage(toStorage(s)), s);
  assert.equal(fromStorage(null), null);
});
```

- [ ] **Step 2: Run the tests to make sure they fail.** `node --test collector/` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement `collector/session.js`.**
- [ ] **Step 4: Run the tests to make sure they pass.** Expected: 3 passed.
- [ ] **Step 5: Implement `collector/index.html` and `collector/app.js`.**
- [ ] **Step 6: Check the page in the built-in browser.** Run `python3 -m http.server 8000 -d collector`. Open `http://localhost:8000/?mouse=1`. The `mouse=1` query lets mouse points count as pen, for desktop checks only. Draw two samples, press **Save session**, and check that the downloaded file matches the schema above.
- [ ] **Step 7: Commit** — `git add collector && git commit -m "feat: iPad stroke collector page"`

---

### Task 6: Session loading and coverage report

**Files:**
- Create: `hw/sessions.py`, `hw/coverage.py`
- Test: `tests/test_sessions.py`, `tests/test_coverage.py`

**Interfaces:**
- Consumes: the session schema (Task 5), `units`, `ngrams`, `count`.
- Produces:
  - `@dataclass Sample(session_id: str, prompt_id: str, text: str, script: Script, kind: str, strokes: list[list[dict]], canvas: dict, line_pitch: float, lines_y: list[float])`
  - `class SessionError(ValueError)` — the message starts with the file name and, when known, the sample index.
  - `load_sessions(folder: Path) -> list[Sample]` — reads every `hw-session-*.json`. Checks: `version == 1`, script is one of the three, every sample has at least one stroke, every stroke has at least one point, `t` does not go down inside a stroke. Duplicate `(session_id, prompt_id)` pairs are kept once.
  - `coverage(samples: list[Sample], corpus_counts: dict[Script, dict[int, Counter]], top: dict[int, int] = {1: 10**9, 2: 300, 3: 200}, need: int = 3) -> dict[Script, dict[int, dict]]` — for each script and n: `{"covered": int, "total": int, "missing": list[tuple[str,...]]}`. `total` is the top-n list size from the corpus. An n-gram is covered when the samples contain it at least `need` times. `missing` is ordered by corpus frequency, most frequent first.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_sessions.py
import json, pytest
from hw.sessions import load_sessions, SessionError

def _write(p, sid, samples, version=1):
    p.write_text(json.dumps({"version": version, "session_id": sid, "created": "x", "device": "ipad", "samples": samples}), encoding="utf-8")

S = {"prompt_id": "roman-word-0", "text": "in", "script": "roman", "kind": "word",
     "canvas": {"w": 10, "h": 10}, "line_pitch": 80, "lines_y": [5],
     "strokes": [[{"x": 0, "y": 0, "t": 0, "p": 0.5}]]}

def test_duplicate_session_counted_once(tmp_path):
    _write(tmp_path / "hw-session-a.json", "a", [S])
    _write(tmp_path / "hw-session-a (1).json", "a", [S])
    assert len(load_sessions(tmp_path)) == 1

def test_bad_session_names_file(tmp_path):
    _write(tmp_path / "hw-session-b.json", "b", [{**S, "strokes": []}])
    with pytest.raises(SessionError, match=r"hw-session-b\.json.*sample 0"):
        load_sessions(tmp_path)

def test_wrong_version_rejected(tmp_path):
    _write(tmp_path / "hw-session-c.json", "c", [S], version=2)
    with pytest.raises(SessionError, match="version"):
        load_sessions(tmp_path)
```

```python
# tests/test_coverage.py
from collections import Counter
from hw.coverage import coverage
from hw.sessions import Sample

def _s(text):
    return Sample("s", text, text, "roman", "word", [[{}]], {}, 80, [])

def test_pair_covered_after_need_samples():
    counts = {"roman": {1: Counter(), 2: Counter({("i","n"): 9, ("o","n"): 5}), 3: Counter()}}
    r = coverage([_s("in"), _s("tin"), _s("pin")], counts, top={2: 2}, need=3)
    assert r["roman"][2] == {"covered": 1, "total": 2, "missing": [("o","n")]}
```

- [ ] **Step 2: Run the tests to make sure they fail.** `uv run pytest tests/test_sessions.py tests/test_coverage.py -v`
- [ ] **Step 3: Implement `hw/sessions.py` and `hw/coverage.py`.**
- [ ] **Step 4: Run the tests to make sure they pass.** Expected: 4 passed.
- [ ] **Step 5: Commit** — `git commit -m "feat: session loading and coverage report"`

---

### Task 7: Command line and owner guide

**Files:**
- Create: `hw/__main__.py`, `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `fetch_corpus`, `count`, `build_prompts`, `write_prompts`, `load_sessions`, `coverage`.
- Produces: `uv run python -m hw <command>`:
  - `corpus [--articles 300]` — writes `data/corpus/{roman,devanagari,kannada}.txt`.
  - `prompts` — builds prompts for the three scripts from `data/corpus/`, mixes them (units, numbers, pairs and triplets first, then words and sentences, scripts in turn), and writes `collector/prompts.json`.
  - `coverage [--sessions data/sessions] [--corpus data/corpus]` — prints one table per script: rows unit / pair / triplet, columns covered, total, percent, and the first 10 missing items.
  - `serve` — prints the Mac's Wi-Fi address (`ipconfig getifaddr en0`) as `http://<ip>:8000`, then runs `http.server` on port 8000 for `collector/`.

- [ ] **Step 1: Write the failing test**

```python
import subprocess, sys

def test_coverage_on_empty_folder(tmp_path):
    (tmp_path / "corpus").mkdir()
    for s in ("roman", "devanagari", "kannada"):
        (tmp_path / "corpus" / f"{s}.txt").write_text("", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "hw", "coverage", "--sessions", str(tmp_path),
                        "--corpus", str(tmp_path / "corpus")], capture_output=True, text=True)
    assert r.returncode == 0 and "roman" in r.stdout
```

- [ ] **Step 2: Run the test to make sure it fails.** `uv run pytest tests/test_cli.py -v`
- [ ] **Step 3: Implement `hw/__main__.py` with `argparse` subcommands.**
- [ ] **Step 4: Run the test to make sure it passes, then run all tests.** `uv run pytest -v && node --test collector/` — Expected: all pass.
- [ ] **Step 5: Write `README.md`** in STE100: (1) run `corpus` and `prompts` once, (2) run `serve` and open the address in iPad Safari, (3) write prompts, (4) press **Save session**, (5) AirDrop or email the file to the Mac, (6) put it in `data/sessions/`, (7) run `coverage`. Add a warning first: "Do not close the Safari tab before you press Save session." Note the matte screen protector from spec 4.1.
- [ ] **Step 6: Run the full flow once for real.** Run `corpus --articles 50`, `prompts`, `serve`. Open the page in the built-in browser with `?mouse=1`, write three samples, save, copy the file to `data/sessions/`, run `coverage`. Expected: three small non-zero covered counts.
- [ ] **Step 7: Commit** — `git add -A && git commit -m "feat: hw command line and owner guide"`
