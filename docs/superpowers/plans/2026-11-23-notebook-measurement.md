# Plan 2 of 6: Notebook measurement — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The owner adds scans of notebook pages, corrects the proposed word boxes and tags strike-outs in a browser page, and gets the notebook distributions of spec 4.2 per script in one JSON file.

**Architecture:** A subpackage `hw/notebook/` reads page images, finds the ruled lines, makes an ink mask, and proposes word boxes. A static page in `labeler/` shows one page with its boxes, and the owner corrects them. The Mac server saves the corrections. A measurement step reads only checked pages and writes `data/notebook/stats.json`. All lengths are in units of the ruled-line pitch, so scan resolution does not change the numbers.

**Tech Stack:** Python 3.12, uv, pytest, numpy, `opencv-python-headless`, Pillow, `pillow-heif` (iPhone HEIC photos), `pypdfium2` (PDF scans), plain HTML/JS, Node `node:test`.

**Spec:** `docs/superpowers/specs/2026-11-20-handwriting-model-design.md` (sections 4.2, 6.3 inputs, 6.4 baseline and margins, 6.6 strike-out rate)

**Owner's capture method (decided here, check it):** Use the **Scan Documents** function of the Files app on the iPad or iPhone. It flattens the page and saves a PDF. Send the PDF to the Mac with AirDrop and put it in `data/notebook/inbox/`. Plain photos (JPEG or HEIC) also work if the page is flat and the camera is straight above it.

## Global Constraints

- Free tools only. No paid APIs. No sudo: all dependencies come from PyPI wheels through `uv`.
- Runs on an M1 MacBook Air, 8 GB. Process one page at a time; do not hold all pages in memory.
- Scripts: `roman`, `devanagari`, `kannada`. Use exactly these three strings everywhere. Roman pages come first.
- Full transcription is not necessary. Word boxes and strike-out tags are enough (spec 4.2).
- Strike-out shapes: exactly `single`, `double`, `scribble` (spec 4.2).
- Every distribution keeps all values, not only the mean (spec 4.2 "the full distribution").
- All lengths are in ruled-line pitch units (pitch = 1.0). Angles are in degrees.
- Notebook images and labels are private: `data/notebook/` is in `.gitignore`.
- The x-height rule in Task 5 is made for Roman. Devanagari has a headline (shirorekha) that makes the densest row. Check `core_band` on real Indic pages before the Indic stats are used (plan 6).
- Docs, UI text and code comments use ASD-STE100 Simplified Technical English.

## Review Focus

1. **A tilted photo or scan** (2–5° rotation). Expected: the page is deskewed from the ruled-line angle before any measurement, so slant and baseline drift do not include the tilt. (Task 1 test `test_tilted_page_is_deskewed`.)
2. **A page with no ruled lines found** (blank paper, bad photo, heavy curl). Expected: import stops for that page with an error that names the file, and other pages continue. (Task 1 test `test_no_ruled_lines_names_file`.)
3. **A ruled line that runs through the ink.** Expected: removing the ruled lines does not cut the strokes in two, so thickness and word boxes stay correct. (Task 2 test `test_ink_crossing_ruled_line_stays_whole`.)
4. **Words above or below the line** (spec 6.4). Expected: a word belongs to the ruled line nearest its baseline, and its baseline offset can be negative or positive. (Task 6 test `test_word_above_line_has_negative_offset`.)
5. **Unchecked or empty pages.** Expected: `stats` uses only pages that the owner marked as checked, and a script with no checked pages is left out of `stats.json` with no crash. (Task 6 test `test_stats_skip_unchecked_pages`.)

## File Structure

- `hw/notebook/__init__.py` — empty.
- `hw/notebook/page.py` — load images and PDFs, find ruled lines, deskew. (Task 1)
- `hw/notebook/ink.py` — ink mask and word-box proposal. (Task 2)
- `hw/notebook/labels.py` — the label file format, load and check. (Task 3)
- `hw/notebook/measure.py` — per-word measurements. (Task 5)
- `hw/notebook/stats.py` — per-page and per-script distributions. (Task 6)
- `hw/__main__.py` — new subcommands `notebook import`, `label`, `notebook stats`. (Tasks 3, 4, 6)
- `labeler/index.html`, `labeler/app.js`, `labeler/boxes.js`, `labeler/boxes.test.mjs`, `labeler/package.json`. (Task 4)
- `tests/notebook/` — `synth.py` (draws test pages), and one test file per module.

Test pages are drawn by `tests/notebook/synth.py` with OpenCV: white background, blue ruled lines at a known pitch, black "words" made of strokes with a known height, thickness, slant and gap. No owner images go into the tests.

---

### Task 1: Page loading, ruled lines, deskew

**Files:**
- Modify: `pyproject.toml` (add `numpy`, `opencv-python-headless`, `pillow`, `pillow-heif`, `pypdfium2`), `.gitignore` (add `data/notebook/`)
- Create: `hw/notebook/__init__.py`, `hw/notebook/page.py`, `tests/notebook/__init__.py`, `tests/notebook/synth.py`, `tests/notebook/test_page.py`

**Interfaces:**
- Produces:
  - `class PageError(ValueError)`
  - `load_pages(path: Path) -> list[tuple[str, np.ndarray]]` — one `(name, BGR uint8 HxWx3)` per page. Gray sources become 3 channels. Color stays, because Task 2 tells blue ruled lines from ink by color. Name is `<file stem>` for an image and `<file stem>-p<N>` (N from 1) for each PDF page. PDF pages render at 200 dpi. HEIC opens through `pillow_heif.register_heif_opener()`. Raises `PageError` naming the file for an unknown type.
  - `@dataclass RuledLines: ys: list[float]; pitch: float; angle: float; x0: int; x1: int` — `ys` in pixels, top to bottom; `x0`/`x1` are the left and right ends of the lines.
  - `find_ruled_lines(image: np.ndarray, name: str) -> RuledLines` — raises `PageError(f"{name}: no ruled lines found")` when fewer than 3 lines are found.
  - `deskew(image: np.ndarray, angle: float) -> np.ndarray`
  - `synth.page(pitch=60, n_lines=8, words=..., angle=0.0) -> np.ndarray` and `synth.word(...)` helpers that later tasks also use.

- [ ] **Step 1: Write the failing tests** in `tests/notebook/test_page.py`:
  - `test_finds_ruled_lines_and_pitch`: a synthetic page with pitch 60 and 8 lines → `len(r.ys) == 8`, `abs(r.pitch - 60) < 1`.
  - `test_tilted_page_is_deskewed`: the same page rotated 3° → `abs(r.angle - 3) < 0.3`; after `deskew`, `find_ruled_lines` gives `abs(angle) < 0.2`.
  - `test_no_ruled_lines_names_file`: a white image → `PageError` with `"blank.png"` in the message.
  - `test_load_pages_reads_png_and_pdf`: write one PNG and a 2-page PDF (made with Pillow `save(..., save_all=True)`) to `tmp_path` → names `["a"]` and `["b-p1", "b-p2"]`, each an HxWx3 `uint8` array.
- [ ] **Step 2: Run** `uv run pytest tests/notebook/test_page.py -v`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** `page.py`. Ruled lines: take the blue-minus-red channel difference (ruled lines are blue, ink is dark grey or black) where the image has color; when the three channels are equal (a gray scan), use the light-grey band. Open the mask with a horizontal kernel of width `W // 8` to keep only long lines. Find the angle with `cv2.HoughLinesP` on that mask (median angle of the long segments). Deskew, then take row-projection peaks for `ys`; the pitch is the median of the differences.
- [ ] **Step 4: Run** the tests again. Expected: 4 PASS.
- [ ] **Step 5: Commit** `feat(notebook): load pages, find ruled lines, deskew`.

### Task 2: Ink mask and word-box proposal

**Files:**
- Create: `hw/notebook/ink.py`, `tests/notebook/test_ink.py`

**Interfaces:**
- Consumes: `RuledLines`, `synth`.
- Produces:
  - `ink_mask(image: np.ndarray, ruled: RuledLines) -> np.ndarray` — `bool` HxW, True for ink. Takes the deskewed BGR page.
  - `@dataclass Box: x: int; y: int; w: int; h: int` (pixels on the deskewed page).
  - `propose_words(ink: np.ndarray, ruled: RuledLines) -> list[Box]` — sorted by text line, then by x.

- [ ] **Step 1: Write the failing tests:**
  - `test_ruled_lines_are_not_ink`: a page with only ruled lines → `ink.sum() == 0`.
  - `test_ink_crossing_ruled_line_stays_whole`: one vertical stroke that crosses a ruled line → `cv2.connectedComponents` on the mask gives exactly 1 component.
  - `test_proposes_one_box_per_word`: one line with 4 synthetic words, gaps of `0.5 * pitch`, letter gaps of `0.1 * pitch` → 4 boxes, each box contains its word's ink bounding box.
  - `test_word_on_second_line_is_separate`: words on two ruled lines → boxes on both, none spans two lines.
- [ ] **Step 2: Run** `uv run pytest tests/notebook/test_ink.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Ink: dark pixels by Otsu threshold on gray, minus ruled-line pixels that are blue and not dark. Words: connected components; drop components smaller than `(0.05 * pitch)**2`; group components into text lines by the ruled line nearest their bottom; inside a line, merge neighbors whose horizontal gap is below `0.25 * pitch`. The owner corrects the result, so this threshold only sets the starting point.
- [ ] **Step 4: Run** the tests. Expected: 4 PASS.
- [ ] **Step 5: Commit** `feat(notebook): ink mask and word-box proposal`.

### Task 3: Label files and `notebook import`

**Files:**
- Create: `hw/notebook/labels.py`, `tests/notebook/test_labels.py`
- Modify: `hw/__main__.py` (subcommand `notebook import`), `README.md` (section "Add notebook pages")

**Interfaces:**
- Consumes: `load_pages`, `find_ruled_lines`, `deskew`, `ink_mask`, `propose_words`, `Box`, `PageError`.
- Produces:
  - Label file `data/notebook/labels/<name>.json`:
    `{"version": 1, "page": "<name>.png", "script": "roman", "checked": false, "pitch": float, "ruled_ys": [float], "x0": int, "x1": int, "words": [{"x": int, "y": int, "w": int, "h": int, "strike": null}]}`.
    `strike` is `null`, `"single"`, `"double"` or `"scribble"`.
  - Deskewed page image `data/notebook/pages/<name>.png`.
  - `class LabelError(ValueError)`; `load_label(path: Path) -> dict` (checks the format, raises `LabelError` naming the file and the word index).
  - `import_pages(inbox: Path, out: Path, script: str) -> list[str]` — returns the imported names, skips names that already have a label file (so the owner's corrections are never overwritten), prints `PageError` messages and continues.
  - CLI: `uv run python -m hw notebook import [--inbox data/notebook/inbox] [--script roman]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_import_writes_page_and_label`: one synthetic PNG in an inbox → `pages/x.png` and `labels/x.json` exist; `load_label` gives `checked is False` and 4 words.
  - `test_import_never_overwrites_a_label`: import, edit the label (`checked: true`), import again → the label still has `checked: true`.
  - `test_import_continues_after_bad_page`: a blank PNG and a good PNG → the good page is imported and the result names only the good page.
  - `test_bad_strike_value_names_word`: a label with `"strike": "wavy"` → `LabelError` with `"word 0"` in the message.
- [ ] **Step 2: Run** `uv run pytest tests/notebook/test_labels.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `labels.py` and the subcommand.
- [ ] **Step 4: Run** the tests. Expected: 4 PASS.
- [ ] **Step 5: Commit** `feat(notebook): label files and notebook import`.

### Task 4: Labeler page and `label` server

**Files:**
- Create: `labeler/index.html`, `labeler/app.js`, `labeler/boxes.js`, `labeler/boxes.test.mjs`, `labeler/package.json` (`{"type":"module"}`)
- Modify: `hw/__main__.py` (subcommand `label`), `tests/test_cli.py`, `README.md`

**Interfaces:**
- Consumes: the label file format, `load_label`, `LabelError`.
- Produces:
  - `boxes.js` (pure, no DOM): `hit(words, x, y) -> index | -1`; `merge(words, i, j) -> words` (one box that covers both, `strike` from `i`); `split(words, i, x) -> words` (two boxes at x); `remove(words, i)`; `add(words, box)`; `setStrike(words, i, kind)` where kind is `null|"single"|"double"|"scribble"`. Each returns a new array and keeps the order by line, then x.
  - Server `uv run python -m hw label [--port 8001]` on `127.0.0.1` only (the labeler runs on the Mac). Routes: `GET /api/pages` → `[{"name", "checked"}]`; `GET /pages/<name>.png`; `GET /api/labels/<name>`; `POST /api/labels/<name>` → checks with `load_label` rules, saves, 400 with the message on error. `<name>` must match `[A-Za-z0-9._-]+`.
  - Page controls (UI text): click a box to select it; drag on empty paper to add a box; **Delete** removes; **M** merges with the next box on the line; **S** then a click splits; **1** single, **2** double, **3** scribble, **0** no strike-out; a script selector; **Page checked** checkbox; **Save** and **Next page**.

- [ ] **Step 1: Write the failing tests:**
  - `boxes.test.mjs`: `merge covers both boxes`, `split at x gives two boxes`, `setStrike rejects unknown kind` (throws), `hit finds the box under the point`.
  - `tests/test_cli.py::test_label_server_saves_and_rejects`: start the handler on port 0 with a tmp data folder → POST a valid label returns 200 and the file changes; POST `"strike": "wavy"` returns 400; GET `/api/labels/..%2Fx` returns 400 or 404.
- [ ] **Step 2: Run** `node --test labeler/boxes.test.mjs` and `uv run pytest tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `boxes.js`, the handler (a `SimpleHTTPRequestHandler` subclass like `hw.__main__.Handler`, with `Cache-Control: no-store`), and the page. The page draws the image on a canvas, scaled to fit the window, with boxes on top; struck-out boxes are red, others green.
- [ ] **Step 4: Run** the tests. Expected: PASS. Then check by hand in the Browser pane: import one synthetic page, open the labeler, merge two boxes, tag one as `double`, save, reload → the changes stay.
- [ ] **Step 5: Commit** `feat(labeler): correct word boxes and tag strike-outs`.

### Task 5: Per-word measurements

**Files:**
- Create: `hw/notebook/measure.py`, `tests/notebook/test_measure.py`

**Interfaces:**
- Consumes: `synth`.
- Produces (all take `word: np.ndarray`, the `bool` ink crop of one box, and `pitch: float`; lengths are in pitch units):
  - `core_band(word) -> tuple[int, int]` — top and bottom rows of the x-height band: the rows around the peak whose ink count is at least half of the peak row count.
  - `x_height(word, pitch) -> float` — `(bottom - top) / pitch`.
  - `baseline_row(word) -> int` — the bottom row of the core band.
  - `thickness(word, pitch) -> float` — `2 * ink_area / perimeter / pitch` (perimeter from `cv2.findContours` with `cv2.arcLength`). This is the mean stroke width for thin strokes.
  - `slant(word) -> float` — degrees, positive leans right: the shear angle in −45…45 (step 1°) that maximizes the sum of squared column counts of the sheared word.

- [ ] **Step 1: Write the failing tests** with synthetic words at pitch 60:
  - `test_x_height`: letters with a core of 24 px and ascenders of 40 px → `abs(x_height - 0.4) < 0.04`.
  - `test_thickness`: strokes drawn 4 px wide → `abs(thickness * 60 - 4) < 1`.
  - `test_slant`: vertical strokes sheared by 15° to the right → `abs(slant - 15) < 2`; unsheared → `abs(slant) < 2`.
  - `test_baseline_row`: core bottom at row 30 of the crop, a descender to row 45 → `abs(baseline_row - 30) <= 2`.
- [ ] **Step 2: Run** `uv run pytest tests/notebook/test_measure.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `measure.py`.
- [ ] **Step 4: Run** the tests. Expected: 4 PASS.
- [ ] **Step 5: Commit** `feat(notebook): x-height, thickness, slant, baseline per word`.

### Task 6: Page statistics and `notebook stats`

**Files:**
- Create: `hw/notebook/stats.py`, `tests/notebook/test_stats.py`
- Modify: `hw/__main__.py` (subcommand `notebook stats`), `README.md`

**Interfaces:**
- Consumes: `load_label`, `ink_mask`, `RuledLines`, everything in `measure.py`.
- Produces:
  - `page_stats(page: np.ndarray, label: dict) -> dict[str, list[float]]` with these keys, each a list of values (spec 4.2):
    - `x_height`, `thickness`, `slant` — one value per word that is not struck out.
    - `gap` — horizontal gap between neighboring words on the same text line, in pitch units.
    - `baseline_offset` — word baseline minus its ruled line, in pitch units. Positive is below the line. A word belongs to the ruled line nearest its baseline.
    - `drift_slope` — per text line, the slope of a straight-line fit of baseline offset against x (pitch units per pitch); only lines with 3 or more words.
    - `drift_resid` — per text line, the standard deviation of the residuals of that fit.
    - `left_margin`, `right_end` — per text line, the first word's left edge minus `x0`, and `x1` minus the last word's right edge.
    - `strike` — per word: 0 for none, 1 single, 2 double, 3 scribble.
  - The page on disk is already deskewed, so `page_stats` builds `RuledLines(ys=label["ruled_ys"], pitch=label["pitch"], angle=0.0, x0=label["x0"], x1=label["x1"])` for `ink_mask`.
  - `script_stats(labels_dir: Path, pages_dir: Path) -> dict[str, dict]` — per script, the concatenated lists plus `"pages": int`, `"words": int`, `"strike_rate": float`, and `"strike_shapes": {"single": n, "double": n, "scribble": n}`. Reads only labels with `checked: true`, one page at a time.
  - CLI: `uv run python -m hw notebook stats` writes `data/notebook/stats.json` and prints, per script, the median and the 10th and 90th percentile of each list, and the strike-out rate.

- [ ] **Step 1: Write the failing tests:**
  - `test_gaps_in_pitch_units`: 4 words with gaps of 30 px at pitch 60 → `gap == approx([0.5, 0.5, 0.5], abs=0.05)`.
  - `test_word_above_line_has_negative_offset`: one word with its baseline 12 px above its ruled line → `baseline_offset ≈ -0.2`.
  - `test_struck_words_count_for_rate_only`: 4 words, one tagged `double` → `strike_rate == 0.25`, `strike_shapes["double"] == 1`, and `x_height` has 3 values.
  - `test_stats_skip_unchecked_pages`: one checked Roman page and one unchecked Kannada page → result keys are `{"roman"}`, and an empty labels folder gives `{}`.
- [ ] **Step 2: Run** `uv run pytest tests/notebook/test_stats.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `stats.py` and the subcommand.
- [ ] **Step 4: Run** the whole suite: `uv run pytest -q` and `node --test collector/session.test.mjs labeler/boxes.test.mjs`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(notebook): page statistics and notebook stats`.

---

## After the plan: the owner's first run

1. Scan 5 Roman notebook pages with **Scan Documents** in the Files app. AirDrop the PDF to the Mac.
2. Put the PDF in `data/notebook/inbox/`, then run `uv run python -m hw notebook import`.
3. Run `uv run python -m hw label` and open `http://127.0.0.1:8001` on the Mac.
4. Correct the boxes, tag the strike-outs, tick **Page checked**, and press **Save** for each page.
5. Run `uv run python -m hw notebook stats`.
