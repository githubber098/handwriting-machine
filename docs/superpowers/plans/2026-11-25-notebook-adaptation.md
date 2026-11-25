# Plan 4 of 6: Rendering and notebook adaptation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hw write` draws a line whose letter size, slant, pen width, ink color, word gaps and baseline offsets match the owner's notebook measurements, not the iPad.

**Architecture:** Plan 2 measures notebook words into `data/notebook/stats.json`. This plan adds the ink color to those stats, then measures model A's own words with the same measure functions (`hw.notebook.measure`), and stores one size factor and one shear angle in `data/model/calibration.json`. A new module `hw/model/render.py` loads both files into a `Style`, applies the size and shear to the pen path, samples each word's gap, baseline offset and pen width from the notebook values, and draws the ink with the notebook color and grain.

**Tech Stack:** Python 3.12, uv, pytest, numpy, opencv-python-headless (all present).

**Spec:** `docs/superpowers/specs/2026-11-20-handwriting-model-design.md` (sections 4.2, 6.2, 6.3, 6.4 word gaps and baseline only, 7 "Statistics match")

## Global Constraints

- Free tools only. No sudo. No new dependency.
- Roman only. Use the script string `roman`.
- All lengths are in ruled-line pitch units (pitch = 1.0). The owner's line gap is 7.5 mm.
- Owner decision (2026-11-25): pen width is constant along a word. Each word gets one width sampled from the notebook `thickness` values. Model A has no pressure or speed output, so spec 6.2's pressure and speed variation is not built.
- "The first version uses measurement and adjustment only" (spec 6.3): no image model.
- Keep the stroke order and every stroke the model draws (spec 1). Size and shear change positions only.
- The notebook measure functions are the only rulers. Measure model words with `hw.notebook.measure.x_height` and `slant`, never with a second, new method, so both sides are measured the same way.
- Not in this plan (plan 5): the ruled page, line breaks, margins, baseline drift, neat mode, strike-outs.
- `data/` stays out of git.
- Docs, CLI text and code comments use ASD-STE100 Simplified Technical English.

## Review Focus

1. **No `stats.json`, or no `roman` section in it.** Expected: `hw write` stops with an error that names `uv run python -m hw notebook stats`. It must not draw with silent defaults. (Task 3 test `test_missing_stats_names_the_command`.)
2. **No `calibration.json` yet.** Expected: `hw write` still works with size factor 1.0 and shear 0, and prints one line that says to run `hw model calibrate`. (Task 3 test `test_no_calibration_means_no_change`.)
3. **A calibration result far outside normal** (bad stats, a broken model). Expected: the size factor is clamped to 0.5–2.0 and the shear to ±20°, with a printed warning. (Task 2 test `test_calibration_is_clamped`.)
4. **A word the x-height measure cannot read** (only dots, or an empty mask gives 0 or NaN). Expected: calibration skips it and uses the rest; fewer than 10 readable words is an error. (Task 2 test `test_unreadable_words_are_skipped`.)
5. **The same seed twice.** Expected: the same image, pixel for pixel, including widths, gaps, offsets and ink grain. (Task 3 test `test_same_seed_same_image`.)

---

### Task 1: Ink color in the notebook stats

**Files:**
- Modify: `hw/notebook/stats.py` (`page_stats`, `script_stats`)
- Test: `tests/notebook/test_stats.py`

**Interfaces:**
- Produces: in `stats.json`, per script, `"ink_bgr": [b, g, r]` (median BGR of ink pixels in clean word boxes, 0–255 floats) and `"ink_sd": float` (the standard deviation of the ink pixels' grey level, 0–255).

- [ ] **Step 1: Write the failing test** `test_stats_hold_the_ink_color`: build one labeled page whose clean word box holds ink of BGR (150, 70, 40) with grey noise of SD 8. Assert `ink_bgr` is within 3 of (150, 70, 40) per channel and `ink_sd` is within 2 of 8. Assert a struck-out word's pixels do not count (give it BGR (0, 0, 200) and check the median does not move).
- [ ] **Step 2: Run it.** `uv run pytest tests/notebook/test_stats.py -q`. Expected: FAIL, `KeyError: 'ink_bgr'`.
- [ ] **Step 3: Implement.** `page_stats` also returns the ink pixels' BGR rows of clean words (key `ink`, a list of `[b, g, r]`). `script_stats` takes the median per channel and the SD of the grey level over all pages, and drops the raw `ink` list before it writes the JSON.
- [ ] **Step 4: Run all tests, then the real stats.** `uv run pytest -q`, then `uv run python -m hw notebook stats`. Expected: PASS, and `stats.json` has a blue `ink_bgr` (blue channel highest).
- [ ] **Step 5: Commit.** `git commit -m "feat(notebook): measure the ink color"`

---

### Task 2: Calibrate size and slant against the notebook

**Files:**
- Create: `hw/model/calibrate.py`
- Modify: `hw/__main__.py` (new command `model calibrate`)
- Test: `tests/model/test_calibrate.py`

**Interfaces:**
- Consumes: `hw.model.write.write_word(net, norm, word, bias, seed) -> (strokes, hit_limit)`, `sheet_words(sessions)`, `hw.notebook.measure.x_height(mask, pitch)`, `slant(mask)`.
- Produces:
  - `shear(strokes: list[np.ndarray], degrees: float) -> list[np.ndarray]`: positive leans right; `x' = x - y * tan(degrees)` (y points down).
  - `measure_word(strokes: list[np.ndarray], pitch_px: int = 60) -> tuple[float, float]`: (x-height in pitch units, slant in degrees). It draws the strokes as a bool mask with a 0.07-pitch pen and calls the notebook functions.
  - `calibrate(measured: list[tuple[float, float]], target: dict) -> dict`: `{"x_scale": float, "shear_deg": float}`. `x_scale = median(target x_height) / median(measured x-height)`, `shear_deg = median(target slant) - median(measured slant)`. Clamp to 0.5–2.0 and ±20°.
  - `data/model/calibration.json` with those two keys plus `"measured"` and `"target"` medians.

- [ ] **Step 1: Write the failing tests.**
  - `test_shear_leans_right`: a vertical bar from (0, 0) to (0, -1), sheared by 10°, has its top at x = tan(10°).
  - `test_measure_word_reads_slant_and_height`: a drawn "n"-like path (two vertical bars of height 0.13 joined at the top), sheared by 8°: `measure_word` gives x-height within 0.02 of 0.13 and slant within 2° of 8.
  - `test_calibration_matches_medians`: measured [(0.10, 2.0)]*5, target `{"x_height": [0.13]*5, "slant": [-0.5]*5}` gives `x_scale` 1.3 and `shear_deg` -2.5.
  - `test_calibration_is_clamped`: measured x-height 0.01 against target 0.13 gives `x_scale` 2.0; slant 40° against 0 gives -20.
  - `test_unreadable_words_are_skipped`: measured values with 0.0 and NaN x-heights are left out; with fewer than 10 readable, `calibrate` raises `ValueError` that says "fewer than 10".
- [ ] **Step 2: Run them.** `uv run pytest tests/model/test_calibrate.py -q`. Expected: FAIL, module not found.
- [ ] **Step 3: Implement** `hw/model/calibrate.py` with the signatures above. The command `uv run python -m hw model calibrate` writes each of the 20 sheet words with seeds 0–2 at the default bias, measures them, calls `calibrate` with `stats.json`'s `roman` section, writes `calibration.json`, and then measures the same 60 words again with the size and shear applied. It prints one table: the notebook median, the model median before, and the model median after, for x-height and slant.
- [ ] **Step 4: Run all tests, then the real calibration.** `uv run pytest -q`, then `uv run python -m hw model calibrate`. Expected: PASS. In the table, the "after" medians are within 10% (x-height) and 2° (slant) of the notebook medians. If not, ledger the numbers and rule on one more pass of the same method.
- [ ] **Step 5: Commit.** `git commit -m "feat(model): calibrate size and slant to the notebook"`

---

### Task 3: Draw a line in the notebook style

**Files:**
- Create: `hw/model/render.py`
- Modify: `hw/model/write.py` (`write_line` takes a `Style`; the guessed `WORD_GAP` and `BASELINE_SD` go), `hw/__main__.py` (`write` and `model sheet` use the style)
- Test: `tests/model/test_render.py`, `tests/model/test_write.py` (the line tests use a test style)

**Interfaces:**
- Consumes: `calibrate.shear`, `stats.json` (`thickness`, `gap`, `baseline_offset`, `ink_bgr`, `ink_sd`), `calibration.json`.
- Produces:
  - `@dataclass Style`: `thickness: np.ndarray`, `gap: np.ndarray`, `baseline_offset: np.ndarray` (notebook values, pitch units), `ink_bgr: tuple[float, float, float]`, `ink_sd: float`, `x_scale: float = 1.0`, `shear_deg: float = 0.0`.
  - `load_style(stats: Path, calibration: Path) -> Style`. A missing `stats.json` or `roman` section raises `StyleError` with the text `Run: uv run python -m hw notebook stats`. A missing `calibration.json` gives `x_scale` 1.0 and `shear_deg` 0.0.
  - `write_line(net, norm, text, bias, seed, style: Style) -> list[Word]` where `@dataclass Word: strokes: list[np.ndarray]; width: float`. Per word, with `rng = np.random.default_rng(seed)`: scale the strokes by `x_scale` and shear by `shear_deg`; draw `width`, `gap` and `baseline_offset` from the style arrays with `rng.choice`. The ink-edge gap is the notebook gap, so the gap between stroke centers is `gap + width`. The word's baseline (the 80th percentile of its y values) goes to `baseline_offset` (positive is below the ruled line at y = 0).
  - `render(words: list[Word], style: Style, seed: int | None, pitch_px: int = 156) -> np.ndarray` (BGR). It draws each word's pen mask at its own width, fills the mask with `ink_bgr` plus grey noise of SD `ink_sd` (smoothed with a 1-pixel Gaussian, from `np.random.default_rng(seed)`), and draws the ruled line at y = 0.
  - `model sheet` draws each tile with `render(write_line(net, norm, word, bias, seed, style), style, seed)`. `draw` in `write.py` stays only for its own tests and `measure_word`.

- [ ] **Step 1: Write the failing tests.**
  - `test_missing_stats_names_the_command`: `load_style(tmp/"none.json", ...)` raises `StyleError` matching `notebook stats`.
  - `test_no_calibration_means_no_change`: with a stats file and no calibration file, `x_scale == 1.0` and `shear_deg == 0.0`.
  - `test_gaps_and_offsets_come_from_the_notebook`: a style with `gap=[0.8]`, `baseline_offset=[-0.09]`, `thickness=[0.07]` and an untrained net: every ink-edge gap is 0.8 ± 0.01, and every word's 80th-percentile y is -0.09 ± 0.01.
  - `test_render_width_is_the_word_width`: one straight stroke at width 0.07, measured with `hw.notebook.measure.thickness` on the rendered ink mask, gives 0.07 ± 10%.
  - `test_render_uses_the_ink_color`: the median color of the ink pixels is within 5 of `ink_bgr`.
  - `test_same_seed_same_image`: two `write_line` + `render` runs with seed 3 give equal arrays.
- [ ] **Step 2: Run them.** `uv run pytest tests/model/test_render.py -q`. Expected: FAIL, module not found.
- [ ] **Step 3: Implement** `render.py`, the new `write_line`, and the CLI. `write` loads the style before it loads the model, so a missing stats file fails fast. Without `calibration.json`, `write` prints `No calibration: run uv run python -m hw model calibrate`. Update the old `write_line` tests in `test_write.py` to pass a test style (they keep their names and assertions on letters and dots).
- [ ] **Step 4: Run all tests.** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(model): draw lines with the notebook's size, slant, pen, ink, gaps and baselines"`

---

### Task 4: Check against the notebook and document

**Files:**
- Modify: `README.md` (the "Model" section: the calibrate step and what `write` now changes)

- [ ] **Step 1: Make the owner's check images.** Run `uv run python -m hw write "This is a test to see if the handwriting model works well." --seed N --out data/model/test-sentence/run-N.png` for N = 0–9, and stack them in `data/model/test-sentence/all.png`. Crop one line of a real notebook page from `data/notebook/pages/` at the same pitch in pixels, and put it on top of the stack as the reference.
- [ ] **Step 2: The acceptance gate.** All of these must be true, with the numbers in the ledger:
  1. `hw model calibrate`'s "after" medians are within 10% (x-height) and 2° (slant) of the notebook (spec 7, statistics match).
  2. Over the 10 runs, the median ink-edge word gap is within 10% of the notebook median gap, and the median pen width is within 10% of the notebook median thickness. Measure both on the rendered image with the notebook functions.
  3. Send `all.png` to the owner. The owner says whether the generated lines look like the notebook line on top. Record the answer.
- [ ] **Step 3: Update the README.** Add the calibrate command, when to run it again (after each fine-tune and after `hw notebook stats` changes), and say that size, slant, pen width, ink, gaps and baselines now come from the notebook.
- [ ] **Step 4: Commit.** `git commit -m "docs(model): calibrate and notebook style"`
