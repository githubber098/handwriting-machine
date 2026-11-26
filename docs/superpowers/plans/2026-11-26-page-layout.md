# Plan 5 of 6: Page layout, neat mode and strike-outs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hw page` writes a text as full ruled notebook pages (PNG), with the notebook's margins, line breaks, baseline drift and strike-out rate, and a neat mode.

**Architecture:** Plan 4 writes one line: `write_line` generates each word, then puts it next to the last one. This plan splits that into two parts: `make_word` (generate, scale, shear, pen widths; the word starts at x = 0 with its baseline at y = 0) and a new `layout` in `hw/model/page.py` that puts words on the ruled lines of a page. A new `hw/model/strike.py` invents a struck first draft with a small 3-word model trained on the Roman corpus in under a second, and draws the strike over it. The owner's text is always the final version: it goes above the struck draft or after it. `render_page` draws the ruled lines, the margin line and the words with the plan 4 ink.

**Tech Stack:** Python 3.12, uv, pytest, numpy, opencv-python-headless (all present).

**Spec:** `docs/superpowers/specs/2026-11-20-handwriting-model-design.md` (sections 1, 2 anti-goals, 4.2, 6.4, 6.5, 6.6, 7)

## Global Constraints

- Free tools only. No sudo. No new dependency. Roman only.
- All lengths are in ruled-line pitch units (pitch = 1.0, 7.5 mm). y points down. Line k of a page has its ruled line at y = k.
- Page geometry, measured from the 6 checked notebook pages (2026-11-26): `LINES = 34` ruled lines; `LINE_WIDTH = 25.0` from the margin line to the right page edge; `MARGIN = 3.0` of paper left of the margin line; `TOP = 2.0` of paper above the first ruled line. Keep these as constants in `hw/model/page.py`.
- Every distribution comes from `data/notebook/stats.json` through `load_style`, trimmed with the existing `_middle` (5–95 percentile). Never hard-code a notebook distribution.
- Neat mode amounts are settings (spec 6.5), as constants in `page.py`: `NEAT_GAP = 0.5` (gaps move halfway to their mean), `NEAT_SIZE = 1.05` (letters 5% bigger), `NEAT_OFFSET = 0.05` (baseline within ±0.05 pitch of the ruled line), no strike-outs.
- Owner decision (2026-11-26), replaces spec 6.6 "then writes the correct word": strike-outs are fully automatic, with no language model and no measurable time cost. The 17 struck boxes on the 6 pages show 3 kinds, counted by hand: `KINDS = {"above": 7, "delete": 6, "start": 2}`.
  - `above`: 1–3 draft words are struck (`ABOVE_RUN = {1: 4, 2: 2, 3: 1}`), and the next 1 or 2 real words (`ABOVE_WORDS = {1: 6, 2: 1}`) are written above them, baseline `ABOVE_Y = -0.6` pitch (measured 0.49–0.71 above the line). Real words that do not fit above the struck run continue on the line after it.
  - `delete`: 1 draft word is struck, then the real text continues on the line.
  - `start`: the first 1–2 letters of a draft word are struck, then the real word follows with a gap of 0.1 pitch.
- The same seed gives the same pages, pixel for pixel.
- Plan 4 behavior of `hw write` does not change.
- `data/` stays out of git. Docs, CLI text and comments use ASD-STE100.

## Review Focus

1. **A text longer than one page.** Expected: the words go on to page 2, 3, …; files are `<out>` for page 1 and `<out stem>-2.png`, `-3.png` for the next. Above `MAX_PAGES = 5`, the command stops before it generates anything. (Task 2 `test_text_flows_onto_a_second_page`, Task 4 `test_too_long_text_stops_first`.)
2. **A word wider than a whole line** (a long URL). Expected: it goes alone on a new line and runs past the right edge; it never loops or drops. (Task 2 `test_word_wider_than_a_line_gets_its_own_line`.)
3. **Newlines and blank lines in the text.** Expected: a newline starts a new ruled line; a blank line leaves one ruled line empty, as between paragraphs in the notebook. (Task 2 `test_blank_line_leaves_a_line_empty`.)
4. **A draft the 3-word model cannot make** (unknown previous words, the draft equals the real words, a draft word with letters outside model A's vocabulary). Expected: back off to 2-word, then 1-word counts; never strike the real word itself; skip the event if no draft differs, and move it to a later word so the rate stays near the notebook rate. (Task 3 `test_draft_is_never_the_real_words`, `test_unknown_context_still_gives_a_draft`.)
5. **Old `stats.json` without the page keys.** Expected: the error names `uv run python -m hw notebook stats`. (Task 1 `test_missing_page_stats_names_the_command`.)

---

### Task 1: Page statistics in `Style`, and `make_word`

**Files:**
- Modify: `hw/model/render.py` (`Style`, `load_style`), `hw/model/write.py` (`write_line`)
- Test: `tests/model/test_render.py`, `tests/model/test_write.py`

**Interfaces:**
- Produces: `Style` gains `left_margin: np.ndarray`, `right_end: np.ndarray`, `drift_slope: np.ndarray`, `strike_rate: float`, `strike_shapes: dict[str, int]`, all with defaults so old callers still build a `Style` (arrays default to `np.zeros(1)`, rate 0.0, shapes `{}`).
- Produces: `make_word(net, norm, word: str, bias: float, seed: int | None, style: Style, rng: np.random.Generator, size: float = 1.0) -> Word` in `write.py`. Its leftmost ink is at x = 0 and its `word_baseline` is at y = 0.

- [ ] **Step 1: Write the failing tests**
  - `test_style_has_page_stats(tmp_path)`: a stats file with `left_margin [-1.5, 0.1, 0.2, 0.3 …]`, `right_end`, `drift_slope`, `strike_rate 0.014`, `strike_shapes {"single": 8, "double": 3, "scribble": 5}` loads into those fields; `style.left_margin.min() >= 0` (owner, 2026-11-26: lines that start left of the margin line begin with a pointer such as "->" or "1."; they are left out of `left_margin`, not moved).
  - `test_missing_page_stats_names_the_command(tmp_path)`: stats with `ink_bgr` but no `right_end` raises `StyleError` whose text contains `hw notebook stats`.
  - `test_make_word_starts_at_zero(monkeypatch)`: with `write_word` patched to return a fixed word, `make_word(...).strokes` has min x 0 and `word_baseline` 0 (±1e-6), and `size=1.05` makes it 1.05 times as wide as `size=1.0`.
- [ ] **Step 2:** Run `uv run pytest tests/model -q`. Expected: the 3 new tests fail.
- [ ] **Step 3:** Implement. `load_style` reads the new keys. `make_word` holds the per-word part of the current `write_line` loop (scale by `style.x_scale * size`, shear, widths, move to x = 0 and baseline 0). `write_line` calls `make_word` and then adds its gap and offset as now.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass, the old `write_line` tests unchanged.
- [ ] **Step 5:** Commit `feat(model): page statistics in Style; make_word puts a word at the origin`.

### Task 2: `layout`

**Files:**
- Create: `hw/model/page.py`
- Test: `tests/model/test_page.py`

**Interfaces:**
- Consumes: `Word`, `Style`, `_middle` (Task 1).
- Produces: `tokens(text: str) -> list[str | None]` (words; `None` is a forced new line; a blank line gives two `None`).
- Produces: `Edit(struck: list[Word], above: list[Word], tight: bool = False)` dataclass in `page.py`: one strike-out. `struck` words already carry their strike strokes (Task 3). `tight` is the `start` kind: the next word follows at 0.1 pitch.
- Produces: `layout(words: list[Word | Edit | None], style: Style, rng: np.random.Generator, neat: bool = False) -> list[list[Word]]`: pages; each `Word` moved to page coordinates (x from the margin line, line k at y = k). An `Edit` places its `struck` words like normal words, as one unit that wraps together; its `above` words start at the left of the struck run with baseline `k + ABOVE_Y`; the first `above` word always goes above; a later one that would end more than 0.5 pitch past the right of the struck run, and all after it, go on the line after the run.

Rules for `layout`, in order:
1. Each line samples `start = rng.choice(style.left_margin)` and `slope = rng.choice(style.drift_slope)`.
2. Gap before a word: `rng.choice(style.gap)` plus the mean half pen widths, as in `write_line`. Neat: `gap = mean + NEAT_GAP * (gap - mean)`.
3. A word that ends past `LINE_WIDTH - RIGHT_MIN` goes to the next line, unless it is the first word of its line. `RIGHT_MIN = float(np.min(style.right_end))`: the 5th percentile after `_middle`, the closest the owner writes to the page edge (0.21 pitch).
4. Word offset = `rng.choice(style.baseline_offset) + slope * (x_mid - LINE_WIDTH / 2)`. Neat: clip to ±`NEAT_OFFSET`.
5. After line `LINES - 1`, start a new page.

- [ ] **Step 1: Write the failing tests** (a fake `Style` with fixed arrays and 1-wide square words):
  - `test_words_wrap_before_the_right_edge`: no word's right ink edge passes `LINE_WIDTH - RIGHT_MIN` unless it is first on its line.
  - `test_text_flows_onto_a_second_page`: 40 lines of words give 2 pages; page 2 line 0 has y near 0.
  - `test_word_wider_than_a_line_gets_its_own_line`: a 30-wide word sits alone on its line.
  - `test_blank_line_leaves_a_line_empty`: `tokens("a b\n\nc")` is `["a", "b", None, None, "c"]`, and `c` is on line 2.
  - `test_neat_mode_narrows_gaps_and_offsets`: with the same rng seed, the gap spread in neat mode is half, and every offset is within ±0.05.
  - `test_edit_writes_above_the_struck_run`: an `Edit` with a 2-wide struck word and a 1-wide above word puts the above word at x = the struck x and y = line − 0.6; with two 1.5-wide above words, the second goes on the line after the struck word.
  - `test_drift_tilts_a_line`: with `drift_slope = [0.02]` and zero offsets, the last word on a full line sits about `0.02 * LINE_WIDTH` lower than the first.
- [ ] **Step 2:** Run `uv run pytest tests/model/test_page.py -q`. Expected: fail, no module.
- [ ] **Step 3:** Implement `tokens` and `layout` in `hw/model/page.py` with the constants from Global Constraints.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): put words on notebook pages`.

### Task 3: Strike-outs

**Files:**
- Create: `hw/model/strike.py`
- Test: `tests/model/test_strike.py`

**Interfaces:**
- Produces: `Drafts.train(text: str) -> Drafts`: lowercase word counts after each 2-word and 1-word context, plus word counts, from the corpus (`data/corpus/roman.txt`, 144 KB). It must take under 1 s. Words are split as `hw.ngrams.words_of` splits them.
- Produces: `Drafts.draft(prev: list[str], real: list[str], n: int, rng) -> list[str] | None`: n words sampled after `prev` (back off 2 words → 1 word → all words), never equal to `real[:n]` as a whole, first letter matching the case of `real[0]`, only letters that model A knows. `None` after 20 failed tries.
- Produces: `strike(word: Word, shape: str, rng) -> Word`: the word with strike strokes added at the end of `strokes`, pen width = the median of its widths. `single`: one stroke across the ink box at y from −0.3 to −0.15, from 0.1 left of the ink to 0.1 right, slope up to ±3°. `double`: two such strokes 0.08 apart. `scribble`: one zigzag stroke with 6 to 10 turns that covers the ink box from y = −0.45 to 0. Shape chosen by `style.strike_shapes` counts.
- Produces: `plan_edits(words: list[str | None], style, drafts: Drafts, rng, on: bool) -> list[str | tuple | None]`: the token list with events put in at rate `style.strike_rate` per word. An event is `("above", draft_words, n_real)`, `("delete", [draft_word])` or `("start", [letters])`, placed before the real word it belongs to. `cmd_page` (Task 4) generates the draft words with `make_word`, calls `strike`, and builds the `Edit` for `layout`. `on=False` returns the list unchanged.

- [ ] **Step 1: Write the failing tests**
  - `test_draft_is_never_the_real_words`: on a corpus of `"the cat sat. the cat ran."`, over 200 seeds, `draft(["the"], ["cat"], 1, rng)` is never `["cat"]`.
  - `test_unknown_context_still_gives_a_draft`: `draft(["zzz", "qqq"], ["sat"], 1, rng)` is a list of one corpus word.
  - `test_draft_keeps_the_capital`: real `["The"]` gives a draft that starts with a capital.
  - `test_strike_adds_strokes_over_the_word`: `single` adds 1 stroke, `double` 2, `scribble` 1; their x span covers the word's ink.
  - `test_event_rate_and_kinds`: 20 000 words of `"model"` with rate 0.014 give between 0.010 and 0.018 events per word, and all 3 kinds appear.
  - `test_strikes_off`: `on=False` returns the input.
  - `test_training_is_fast`: `Drafts.train` on `data/corpus/roman.txt` (skip if the file is missing) takes under 1 s.
- [ ] **Step 2:** Run `uv run pytest tests/model/test_strike.py -q`. Expected: fail, no module.
- [ ] **Step 3:** Implement `hw/model/strike.py` with `KINDS`, `ABOVE_RUN`, `ABOVE_WORDS` from Global Constraints. Put `ABOVE_Y` and `Edit` in `page.py`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): strike out invented first drafts at the notebook rate`.

### Task 4: `render_page` and the `hw page` command

**Files:**
- Modify: `hw/model/render.py`, `hw/__main__.py`, `README.md`
- Test: `tests/model/test_render.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `make_word`, `tokens`, `layout`, `Edit`, `Drafts`, `plan_edits`, `strike`.
- Produces: `render_page(words: list[Word], style: Style, seed: int | None, pitch_px: int = 80) -> np.ndarray`: a page `(TOP + LINES + 1) * pitch_px` high and `(MARGIN + LINE_WIDTH) * pitch_px` wide, with `LINES` ruled lines and a vertical margin line in `LINE`, and the words drawn as in `render`. Move the stroke drawing and grain out of `render` into one helper that both call, so the ink is the same.
- Produces: `uv run python -m hw page TEXT_OR_FILE --out page.png [--seed N] [--bias 1.0] [--neat] [--no-strikes]`. If the argument is a path to an existing `.txt` file, read the text from it. Print `Saved <path>` per page and the number of struck-out words.

- [ ] **Step 1: Write the failing tests**
  - `test_page_has_the_notebook_size`: an empty word list gives an image of the size above with 34 ruled lines.
  - `test_same_seed_same_page`: two calls with seed 3 give the same array.
  - `test_too_long_text_stops_first`: `hw page` with 6 pages of text (by a word count above `MAX_PAGES * 400`) exits with an error before it loads the model. `MAX_PAGES = 5` and `WORDS_PER_PAGE = 400` are constants in `page.py`.
  - `test_page_writes_one_file_per_page` (fake `make_word` that returns 1-wide words): 2 pages of text give `p.png` and `p-2.png`.
- [ ] **Step 2:** Run `uv run pytest -q`. Expected: the 4 new tests fail.
- [ ] **Step 3:** Implement. `cmd_page`: tokens → `Drafts.train` on the corpus → `plan_edits(on=not (neat or no_strikes))` → `make_word` per real and draft word with seed `seed * 1000 + i`, or `None` when there is no seed, as in `write_line` (`size = NEAT_SIZE` in neat mode), `strike` on draft words, one `Edit` per event → `layout` → `render_page` per page. Add a README section "Write a page" with the command and the neat and strike-out options.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): hw page writes full notebook pages`.

### Task 5: Gate — the owner checks a page

- [ ] **Step 1:** Write about 250 words of plain text (no names or personal details) to `data/model/page-test.txt`. Run `hw page` with seeds 0 and 1, normal and neat, into `data/model/page-test/`. Note the time per page.
- [ ] **Step 2:** From the layout of seed 0 (normal), compare gap, left margin and right end medians with the notebook 10–90% range (spec 7 "Statistics match"). Record them in the ledger.
- [ ] **Step 3:** Send the 4 pages and one notebook page (`data/notebook/pages/page4.png`) to the owner. The owner approves by eye or names what is wrong. Fix only what the owner names.
