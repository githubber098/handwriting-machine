# Plan 6 of 6: Piece-joining for Roman — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hw write` and `hw page` put the owner's own recorded common pairs and triplets ("th", "the", "er", "in", …) into the words they write, and model A writes the rest of each word and the joins (spec 6.1 B, Roman).

**Architecture:** A new `hw/model/pieces.py` cuts piece instances out of the owner's iPad samples. Model A is run with teacher forcing over each sample. Its attention gives each pen stroke a letter place, and a piece is all the strokes of its letters. Whole pair and triplet prompts are pieces as they are. A filter keeps only clean cuts, and only pieces with at least 3 instances go into `data/model/pieces.json`. `generate` in `write.py` gets a list of forced pieces. When the attention reaches a piece and the pen is lifted, the recorded offsets go in as model input and output, and then model A continues. A guard falls back to model A alone for the word when the attention does not move past the piece.

**Tech Stack:** Python 3.12, uv, pytest, numpy, torch, opencv-python-headless (all present).

**Spec:** `docs/superpowers/specs/2026-11-20-handwriting-model-design.md` (sections 1, 2 anti-goals, 6.1 B, 8)

## Global Constraints

- Free tools only. No sudo. No new dependency. Roman only.
- A check on the real checkpoint (2026-11-27, 832 word samples) found this:
  - Attention cuts about 3 in 4 pieces correctly. A filter (the most common stroke count, and width 0.8–1.25 of the median) keeps about 9 in 10 clean.
  - Forced pieces work at the start of a word.
  - In the middle of a word, the piece must wait for a pen lift, and model A must choose the move to the piece.
  - The example sheets are `data/model/pieces-kept.png` and `data/model/insert.png`.
- Piece keys are the top `DEFAULT_TOP` pairs (300) and triplets (200) of `hw.ngrams.count(corpus, "roman")`. Matching in sample text is case-sensitive, so "Th" in "The" is never a "th" instance.
- `MIN_INSTANCES = 3`. A piece with fewer instances is left out, because the same recorded shape on every page is the spec's "looks like a font" anti-goal. Do not lower it to fill the store.
- Teacher forcing uses the training path exactly: `owner_items` (pitch units, `simplify`, `to_offsets`), then `(o - norm[:2]) / norm[2:]`. Point `j` gets the attention row `j - 1`, which predicted it.
- Stroke order (spec 1): a piece keeps its strokes in their recorded order. A late stroke (a t-bar, an i-dot, a touch-up drawn after letters to its right) belongs to the letter whose strokes it overlaps most in x, not to the letter the attention was on when it was drawn.
- `hw write`, `hw page` and `hw model sheet` use pieces when `data/model/pieces.json` exists. `--no-pieces` turns them off. Without the file, behavior is plan 5 behavior, with the same seeds giving the same images.
- `data/` stays out of git. Docs, CLI text and comments use ASD-STE100.

## Review Focus

1. **A piece the attention never reaches, or a model that never lifts the pen.** Expected: after `2 * MAX_POINTS_PER_CHAR` steps past the piece's start place without a lift, the word is written by model A alone. There is no endless loop and no missing letter. (Task 3 `test_no_pen_lift_falls_back`.)
2. **Attention that stays behind after a forced piece** (the piece's letters would be written again). Expected: fall back to model A alone for that word, and count it. (Task 3 `test_attention_behind_after_piece_falls_back`.)
3. **A late t-bar drawn after the next letters.** Expected: it is part of the "th" piece, not of a later letter. (Task 1 `test_late_stroke_goes_to_the_letter_it_covers`.)
4. **Old checkpoint, new pieces.json** (pieces cut with another model). Expected: `pieces.json` stores the checkpoint's file time, and `write` prints one line that says to run `hw model pieces` when the two differ. It still writes. (Task 4 `test_stale_pieces_warn`.)
5. **A word with overlapping pieces** ("there" has "the", "he", "her", "er"). Expected: pieces chosen left to right, triplets before pairs, never overlapping. (Task 2 `test_pieces_do_not_overlap`.)

---

### Task 1: Cut piece instances from the samples

**Files:**
- Create: `hw/model/pieces.py`
- Test: `tests/model/test_pieces.py`

**Interfaces:**
- Produces: `stroke_places(net, norm, item: Item) -> list[tuple[int, int, float]]`: for each stroke, `(first point, end point, letter place)`. The place is the attention-weighted mean place over the stroke's points. For a late stroke (it starts more than `LATE = 0.3` pitch left of the right edge of earlier strokes), the place is the place of the earlier stroke that it overlaps most in x.
- Produces: `cut(item: Item, places, start: int, end: int) -> np.ndarray | None`: offsets `(N, 3)` in pitch units of the strokes with place in `[start - 0.5, end - 0.5)`, in recorded order, the first row `[0, 0, end]`. `None` if no stroke is in the range.
- Produces: `build_store(net, norm, items: list[Item], keys: list[str]) -> dict[str, list[np.ndarray]]`:
  1. An item whose text equals a key is a whole instance.
  2. Each other occurrence of a key in an item's text is a cut instance.
  3. Per key, keep instances with the most common stroke count and a width of 0.8 to 1.25 times the median width.
  4. Keep only keys with `MIN_INSTANCES` or more.
- Produces: `save_store(store, path, ckpt_mtime: float)` and `load_store(path) -> tuple[dict, float]`: JSON with offsets as lists.

- [ ] **Step 1: Write the failing tests.** Use a fake `stroke_places` result where you need exact places, and an untrained `Synthesis(len(VOCAB)+1, hidden=8, k=2, m=2)` where only shapes matter.
  - `test_stroke_places_has_one_place_per_stroke`: a 3-stroke item gives 3 tuples with increasing first points.
  - `test_late_stroke_goes_to_the_letter_it_covers`: strokes of "th" drawn as stem t (x 0–0.1), h (x 0.2–0.4), then a bar (x −0.05–0.15) with a raw place of 1.6. The bar gets the stem's place.
  - `test_cut_keeps_recorded_order`: the cut of places `[0.0, 1.0, 2.0, 0.1]` for `start=0, end=2` has strokes 0, 1, 3 in that order.
  - `test_filter_drops_odd_cuts`: five 2-stroke instances of width 1.0 plus one 3-stroke instance plus one of width 2.0 keep the five.
  - `test_rare_pieces_are_left_out`: a key with 2 instances is not in the store.
  - `test_case_matters`: an item "The" gives no "th" instance.
  - `test_store_round_trip(tmp_path)`.
- [ ] **Step 2:** Run `uv run pytest tests/model/test_pieces.py -q`. Expected: fail, no module.
- [ ] **Step 3:** Implement `hw/model/pieces.py`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): cut the owner's common pairs and triplets from the samples`.

### Task 2: Choose pieces for a word

**Files:**
- Modify: `hw/model/pieces.py`
- Test: `tests/model/test_pieces.py`

**Interfaces:**
- Produces: `choose(word: str, store: dict, rng) -> list[tuple[int, int, np.ndarray]]`: `(start, end, offsets)` left to right. At each place, try the triplet, then the pair, from that place. If the store has it, take a random instance and move past it. Otherwise move one letter on.

- [ ] **Step 1: Write the failing tests.**
  - `test_pieces_do_not_overlap`: with keys "the", "he", "her", "er", the word "there" gives places `[(0, 3)]`: "the" is taken first, and no key starts at "re". With "re" added to the store, it gives `[(0, 3), (3, 5)]`.
  - `test_empty_store_gives_nothing`.
  - `test_instance_is_random_but_repeatable`: the same rng seed gives the same instance, and 50 seeds use more than 1 instance.
- [ ] **Step 2:** Run the tests. Expected: fail.
- [ ] **Step 3:** Implement `choose`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): choose recorded pieces for a word`.

### Task 3: Generate with forced pieces

**Files:**
- Modify: `hw/model/write.py` (`generate`, `write_word`, `make_word`)
- Test: `tests/model/test_write.py`

**Interfaces:**
- Produces: `generate(net, norm, text, bias=1.0, seed=None, pieces=()) -> np.ndarray`. `pieces` is the output of `choose`. It raises `PieceError` when a guard fails.
- Produces: `write_word(net, norm, word, bias, seed, store=None, rng=None) -> tuple[list[np.ndarray], bool]`. With a store, it calls `choose`. On `PieceError`, it generates the word again without pieces, with the same seed. It counts fallbacks in a module counter `FALLBACKS`.
- Produces: `make_word(..., store=None)` passes the store and its `rng` to `write_word`.

Rules in `generate` for each piece, in order:
1. The piece waits until the attention argmax is at or past `start`. For `start > 0`, it also waits until the last emitted point has `end = 1` (pen lifted). If no lift comes within `2 * MAX_POINTS_PER_CHAR` steps of the argmax reaching `start`, raise `PieceError`.
2. The next point is sampled from model A as usual. This is the join: the move to where model A puts the next letter. Its `end` is set to 0.
3. Then each piece row from row 1 on (normalized, as in training) is emitted and fed as input. The stop check does not run during the piece.
4. After the piece, if the attention argmax is below `end - 1`, raise `PieceError`.

- [ ] **Step 1: Write the failing tests** with an untrained net and a monkeypatched attention where needed:
  - `test_no_pieces_is_plan_5_output`: `generate(..., pieces=())` equals the current output for 3 seeds.
  - `test_piece_rows_are_in_the_output`: a forced piece at `start = 0` appears unchanged (after the join row) in the output offsets.
  - `test_no_pen_lift_falls_back`: with `e` forced to 0, a piece at `start = 1` raises `PieceError`, and `write_word` returns a word and adds 1 to `FALLBACKS`.
  - `test_attention_behind_after_piece_falls_back`: with phi patched to stay at place 0, `PieceError` is raised.
- [ ] **Step 2:** Run the tests. Expected: fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): write words with the owner's recorded pieces`.

### Task 4: `hw model pieces` and use in write, page and sheet

**Files:**
- Modify: `hw/__main__.py`, `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces: `uv run python -m hw model pieces [--ckpt …]`: builds the store from `owner_items` with the keys above, writes `data/model/pieces.json` and a review sheet `data/model/pieces.png` (the 20 keys with the most instances, up to 12 instances each). It prints the number of keys kept and the 10 most common keys with their counts.
- Produces: `--no-pieces` on `write`, `page` and `model sheet`. Each prints the number of fallbacks when it is above 0.
- Produces: `_pieces(a) -> dict | None` in `__main__.py`: loads the store, or returns `None` with `--no-pieces` or no file. It prints `Pieces are older than the model. Run: uv run python -m hw model pieces` when the stored checkpoint time differs.

- [ ] **Step 1: Write the failing tests.**
  - `test_no_pieces_flag_skips_the_store(monkeypatch)`: `hw write x --no-pieces` never calls `load_store`.
  - `test_stale_pieces_warn(tmp_path, capsys)`: a store with another checkpoint time prints the line above.
- [ ] **Step 2:** Run the tests. Expected: fail.
- [ ] **Step 3:** Implement. In the README "Match the notebook (after each fine-tune)" list, add step 3, `uv run python -m hw model pieces`. Add one line under "Write" about `--no-pieces`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(model): hw model pieces, and pieces in write, page and sheet`.

### Task 5: Gate — the owner compares hybrid and model A alone

- [ ] **Step 1:** Run `hw model pieces`. Record the number of keys kept and the counts of "th", "he", "the", "and", "in", "er" in the ledger. Look at `pieces.png`.
- [ ] **Step 2:** Make a sheet of 20 common words that hold pieces ("the", "that", "there", "other", "where", "water", "thing", "winter", "and", "here", …) × 3 seeds, once with pieces and once with `--no-pieces`, side by side. Record the fallback count.
- [ ] **Step 3:** Make the 4 test pages again with pieces.
- [ ] **Step 4:** Send the sheet, `pieces.png` and the pages to the owner. The owner judges the seams and decides: keep the hybrid on by default, or use model A alone. Fix only what the owner names.
