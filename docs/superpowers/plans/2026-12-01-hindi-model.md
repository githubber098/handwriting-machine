# Model H (Hindi hand) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hw page` writes a Hindi page with a separate model H, and the English output stays the same.

**Architecture:** The model code gets a script setting. The letter list (`VOCAB`), the checkpoint, the calibration, the notebook statistics, the dot rules, the check words and the strike-out drafts are chosen per script. Model H has the same network as model A. It starts from model A's weights, except for the columns that read the letters, which start new. `hw write` and `hw page` select the model from the script of the text. Model H checks its attention on each word and writes the word again if a character was skipped or repeated.

**Tech Stack:** Python 3.12, PyTorch, numpy, OpenCV, `regex`, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-01-hindi-model-design.md` (it builds on `docs/superpowers/specs/2026-11-20-handwriting-model-design.md`).

## Global Constraints

- Script names are the existing ones in `hw/units.py`: `"roman"`, `"devanagari"`. Model H files use `devanagari` in their names.
- Model A files and their behavior do not change. For the same text and seed, `hw page` makes the same English page as before (Task 0 saves the reference).
- Every new parameter defaults to `"roman"`, so all existing callers and tests keep working without edits.
- `data/` is gitignored. Do not commit anything under it.
- Do not change `hw/notebook/measure.py` in this plan. Any later change applies only to Devanagari (spec 5.2).
- Comments and messages use ASD-STE100 Simplified Technical English. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Test command for the whole suite: `uv run pytest -q`.

## Review Focus

1. Text with both scripts (`"नमस्ते hello"`) → a clear error before the model loads, not a `VocabError` deep in generation. Test in Task 3.
2. Hindi text with digits 0-9 or ०-९ (`"कक्षा 5 में"`) → model H. Only digits, or only punctuation → model A. Test in Task 3.
3. A Hindi page when `stats.json` has no `devanagari` entry → a printed note and the English values, not a crash. Test in Task 4.
4. A Hindi word with no matra to swap (`"घर"`) → the strike-out falls back to a corpus draft, and the page still gets its strike-outs. Test in Task 5.
5. A character that is not in the Devanagari letter list (Urdu `ؤ`, an emoji) in a Hindi text → `VocabError` that names the character. Test in Task 1.

---

### Task 0: English reference page

**Files:**
- Create: `tests/test_english_unchanged.py`

This task runs before any code change. The reference lives under `data/`, so it stays local.

- [ ] **Step 1: Save the reference with the code as it is now**

Run: `uv run python -m hw page "The quick brown fox jumps over the lazy dog. My sister wrote two letters to our grandmother last week." --seed 7 --out data/model/english-reference.png`
Expected: `Saved data/model/english-reference.png` and a count of struck words.

- [ ] **Step 2: Write `test_english_page_is_unchanged`**

The test runs the same command (through `subprocess`, `uv run python -m hw page ... --seed 7 --out <tmp_path>/now.png`) and asserts that the two PNG files are byte-equal. It is skipped with `pytest.mark.skipif` when `data/model/finetune.best.ckpt` or the reference is missing.

- [ ] **Step 3: Run it**

Run: `uv run pytest tests/test_english_unchanged.py -q`
Expected: 1 passed.

- [ ] **Step 4: Commit**

```bash
git add tests/test_english_unchanged.py
git commit -m "test(hindi): English page reference before the Hindi work"
```

---

### Task 1: Devanagari letter list and script-aware data

**Files:**
- Modify: `hw/model/data.py`
- Test: `tests/model/test_data.py`

**Interfaces:**
- Produces: `VOCABS: dict[str, str]` with `VOCABS["roman"] is VOCAB` (unchanged string) and `VOCABS["devanagari"] == DEVA_VOCAB`.
- Produces: `encode(text: str, script: str = "roman") -> np.ndarray`.
- Produces: `owner_items(sessions: Path, script: str = "roman") -> list[Item]`.

`DEVA_VOCAB` is fixed forever once a model is trained on it, so its order is part of the design:

```python
DEVA_VOCAB = " !\"'(),-./0123456789:;?" + "".join(
    chr(c) for c in range(0x0900, 0x0971) if unicodedata.name(chr(c), "")) + "‌‍"
```

This is U+0900 to U+0970 (letters, matras, virama, nukta forms, ।, ॥, ०-९, ॰), plus ZWNJ and ZWJ, which the Hindi corpus uses.

- [ ] **Step 1: Write the failing tests**

```python
def test_devanagari_encode():
    ids = encode("किताब।", "devanagari")
    assert len(ids) == 6 and ids.min() >= 1

def test_devanagari_rejects_other_letters():
    with pytest.raises(VocabError, match="ؤ"):
        encode("कؤ", "devanagari")

def test_roman_vocab_unchanged():
    assert VOCABS["roman"] is VOCAB and encode("ab").tolist() == [VOCAB.index("a") + 1, VOCAB.index("b") + 1]

def test_owner_items_by_script(tmp_path):
    # one roman and one devanagari session sample (use the helper the existing tests use to write sessions)
    assert [i.text for i in owner_items(tmp_path, "devanagari")] == ["घर"]
    assert [i.text for i in owner_items(tmp_path)] == ["home"]

def test_corpus_letters_are_in_vocab():
    # skip if data/corpus/devanagari.txt is missing
    chars = [c for c in text if script_of(c) == "devanagari"]
    assert sum(c in DEVA_VOCAB for c in chars) / len(chars) > 0.999
```

- [ ] **Step 2: Run them**

Run: `uv run pytest tests/model/test_data.py -q`
Expected: FAIL, because `VOCABS` and the `script` parameters do not exist.

- [ ] **Step 3: Implement `VOCABS`, `encode(text, script)` and `owner_items(sessions, script)`**

`owner_items` keeps only `s.script == script`. Everything else stays the same.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/model -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add hw/model/data.py tests/model/test_data.py
git commit -m "feat(hindi): Devanagari letter list for model H"
```

---

### Task 2: Model H training from model A

**Files:**
- Create: `hw/model/transfer.py`
- Modify: `hw/model/train.py`, `hw/__main__.py` (`cmd_model_train`, `_model_items` and the `model train` parser)
- Test: `tests/model/test_transfer.py`, `tests/model/test_train.py`

**Interfaces:**
- Consumes: `VOCABS`, `encode(text, script)`, `owner_items(sessions, script)` (Task 1).
- Produces: `transfer(src: dict, dst_vocab: int, sizes: dict) -> dict`. It returns a state dict for `Synthesis(dst_vocab, **sizes)`.
- Produces: `run(items, ckpt, cfg, device, init=None, script="roman") -> dict`. The checkpoint stores `"script": script`.
- Produces: `load_model(ckpt, device="cpu") -> (net, meta)`. `meta["script"]` is `data.get("script", "roman")`, and `net.script` is the same value.
- Produces: `uv run python -m hw model train --stage finetune --script devanagari` → `data/model/devanagari.ckpt` and `data/model/devanagari.best.ckpt`, with init `data/model/finetune.best.ckpt`.

**What `transfer` keeps.** Three weights read the one-hot letters, and their last `vocab` input columns start new:
- `cell1.weight_ih`: input is `[x(3), w(vocab)]`, so it keeps the first 3 columns.
- `lstm2.weight_ih_l0` and `lstm3.weight_ih_l0`: input is `[x(3), h(hidden), w(vocab)]`, so they keep the first `3 + hidden` columns.

The new columns come from a fresh `Synthesis(dst_vocab, **sizes)` made with `torch.manual_seed(0)`. All other tensors are copied unchanged. This includes `window`, which reads `h1`, not the letters.

- [ ] **Step 1: Write the failing tests**

```python
def test_transfer_keeps_pen_motion():
    a = Synthesis(10, hidden=8, k=2, m=3); sizes = dict(hidden=8, k=2, m=3)
    s = transfer(a.state_dict(), 20, sizes)
    b = Synthesis(20, **sizes); b.load_state_dict(s)            # shapes fit
    assert torch.equal(s["cell1.weight_ih"][:, :3], a.cell1.weight_ih[:, :3])
    assert torch.equal(s["lstm2.weight_ih_l0"][:, :11], a.lstm2.weight_ih_l0[:, :11])
    assert torch.equal(s["out.weight"], a.out.weight) and torch.equal(s["window.weight"], a.window.weight)

def test_run_devanagari_from_roman(tmp_path):
    # tiny roman ckpt from run(..., steps=2), then run(devanagari items, init=that, script="devanagari", steps=2)
    data = torch.load(tmp_path / "h.ckpt", weights_only=True)
    assert data["script"] == "devanagari" and data["norm"] == roman_norm
    net, meta = load_model(tmp_path / "h.best.ckpt")
    assert net.vocab == len(VOCABS["devanagari"]) + 1 and net.script == "devanagari"

def test_load_old_ckpt_is_roman(tmp_path):
    # a ckpt saved with no "script" key loads as roman
```

- [ ] **Step 2: Run them**

Run: `uv run pytest tests/model/test_transfer.py tests/model/test_train.py -q`
Expected: FAIL with `ModuleNotFoundError: hw.model.transfer`.

- [ ] **Step 3: Implement `transfer`, then `run(..., script)` and `load_model`**

- `run` builds `Synthesis(len(VOCABS[script]) + 1, ...)` and passes `script` to `_batch` → `encode`.
- When `init` is given and its vocab size is not the new one, `run` calls `transfer`. It keeps `norm` and `sizes` from the init.
- `pick_device` gets `script="roman"` too.

- [ ] **Step 4: Wire the CLI**

- `model train` gets `--script` (choices `roman`, `devanagari`, default `roman`).
- For `devanagari`, only `--stage finetune` is allowed. Otherwise exit with `Error: model H has no pretrain stage; it starts from model A.`
- With `--script devanagari`, items come from `owner_items(sessions, "devanagari")`. The init is `MODEL / "finetune.best.ckpt"` and the checkpoint is `MODEL / "devanagari.ckpt"`.
- If there are fewer than 50 items, exit with `Error: N Hindi samples. Write more on the iPad first (hw serve).`

- [ ] **Step 5: Run the suite**

Run: `uv run pytest -q`
Expected: all pass. This includes `tests/test_english_unchanged.py`.

- [ ] **Step 6: Commit**

```bash
git add hw/model/transfer.py hw/model/train.py hw/__main__.py tests/model/test_transfer.py tests/model/test_train.py
git commit -m "feat(hindi): train model H from model A's pen motion"
```

---

### Task 3: Model choice, Hindi dots and the spelling check

**Files:**
- Modify: `hw/units.py`, `hw/model/write.py`, `hw/__main__.py` (`_writer`, `cmd_write`, `cmd_page`, `cmd_model_sheet`)
- Test: `tests/test_units.py`, `tests/model/test_write.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_model` with `net.script` (Task 2), `encode(text, script)` (Task 1).
- Produces: `text_script(text: str) -> Script`. It returns the one script of the letters in the text. Digits (0-9, ०-९), spaces and punctuation do not count. Text with no letters is `"roman"`. Text with Roman and Devanagari letters raises `ValueError("the text mixes scripts: roman and devanagari")`.
- Produces: `generate(..., trace: list[int] | None = None)`. Each step appends `int(phi[:-1].argmax())`.
- Produces: `spelled_ok(trace: list[int], n: int) -> bool`.
- Produces: `CKPT = {"roman": MODEL / "finetune.best.ckpt", "devanagari": MODEL / "devanagari.best.ckpt"}` in `hw/__main__.py`.

**The spelling check.** Remove repeated values from `trace` (keep the first of each run). The result must:
- start at 0
- go up by exactly 1 each time, with no skip and no step back
- reach at least `n - 1`, where `n` is the number of characters of the word without the space

For `net.script == "devanagari"` only, `write_word` tries up to `SPELL_TRIES = 4` seeds (`seed`, then `seed * 10 + k`, or random when `seed` is None). It returns the first path that passes. If all tries fail, it returns the last path with the second value `True`. That value is the existing `hit_limit` flag. It now means "stopped at the step limit or failed the spelling check", and the page command prints the count. Roman generation does not trace or retry, so the English output stays the same.

**Hindi dots.** `drop_stray_dots(strokes, word, script="roman")` uses `DOTS_DEVA = {"ं": 1, "ँ": 1, "़": 1, "ः": 2, ".": 1, ",": 1, "?": 1, "!": 1, ":": 2}` and `TRAIL_DEVA = {"ः": 2, ".": 1, ",": 1, "!": 2, "-": 1}` for Devanagari.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("text,script", [("कक्षा 5 में", "devanagari"), ("कक्षा ५", "devanagari"),
                                         ("hello", "roman"), ("123 ...", "roman"), ("।", "devanagari")])
def test_text_script(text, script): assert text_script(text) == script

def test_text_script_mixed():
    with pytest.raises(ValueError, match="mixes scripts"): text_script("नमस्ते hello")

def test_spelled_ok():
    assert spelled_ok([0, 0, 1, 2, 2, 3, 4], 4)
    assert not spelled_ok([0, 2, 3, 4], 4)        # skipped 1
    assert not spelled_ok([0, 1, 2, 1, 2, 3], 4)  # went back: a repeat
    assert not spelled_ok([0, 1, 2], 4)           # stopped early

def test_roman_write_word_does_not_retry(monkeypatch): ...   # generate is called once for a roman net

def test_cli_mixed_text_errors(capsys):  # hw write "नमस्ते hello" exits with the mixes-scripts message, before any model loads

def test_cli_hindi_needs_model_h(tmp_path): # with no devanagari.best.ckpt: "Error: data/model/devanagari.best.ckpt is missing. Train model H first (uv run python -m hw model train --stage finetune --script devanagari)."
```

- [ ] **Step 2: Run them**

Run: `uv run pytest tests/test_units.py tests/model/test_write.py tests/test_cli.py -q`
Expected: FAIL on the new names.

- [ ] **Step 3: Implement**

- Add `text_script` to `hw/units.py`, built on `script_of`.
- Add `trace` and `spelled_ok`, the retry, and the dots tables to `hw/model/write.py`. `generate` encodes with `getattr(net, "script", "roman")`.
- In `hw/__main__.py`:
  - `--ckpt` defaults to `None`.
  - `_writer(a, script)` uses `a.ckpt or CKPT[script]`.
  - `cmd_write` and `cmd_page` call `text_script` on the text first and exit with its message on `ValueError`.
  - `cmd_model_sheet` and `cmd_model_calibrate` get `--script`.

- [ ] **Step 4: Run the suite**

Run: `uv run pytest -q`
Expected: all pass, including `tests/test_english_unchanged.py`.

- [ ] **Step 5: Commit**

```bash
git add hw/units.py hw/model/write.py hw/__main__.py tests/
git commit -m "feat(hindi): pick model H from the text, with a spelling check"
```

---

### Task 4: Hindi style, calibration and check words

**Files:**
- Modify: `hw/model/render.py` (`load_style`), `hw/model/write.py` (`sheet_words`), `hw/__main__.py` (`_style`, `cmd_model_calibrate`, `cmd_model_sheet`)
- Test: `tests/model/test_render.py`, `tests/model/test_write.py`

**Interfaces:**
- Consumes: `text_script`, `CKPT`, `--script` on sheet and calibrate (Task 3).
- Produces: `load_style(stats, calibration, script="roman") -> Style`. It reads `data[script]`. If that entry is missing and the script is not `roman`, it prints `No devanagari notebook stats yet: the English values are used.` and reads `data["roman"]`.
- Produces: `CALIBRATION = {"roman": MODEL / "calibration.json", "devanagari": MODEL / "calibration-devanagari.json"}`.
- Produces: `sheet_words(sessions, script="roman") -> list[str]`, with `SHEET_WORDS_DEVA`, a tuple of 36 common everyday Hindi words of 2 to 4 aksharas. Pick them from the 300 most common words in `data/corpus/devanagari.txt`. Use no names, and write the tuple into the code.
- `cmd_model_calibrate --script devanagari` uses `stats[script]` and falls back to `roman` the same way.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_style_falls_back_to_roman(tmp_path, capsys):
    # stats.json with only "roman"
    s = load_style(stats, tmp_path / "none.json", "devanagari")
    assert s.gap.tolist() == load_style(stats, tmp_path / "none.json").gap.tolist()
    assert "English values" in capsys.readouterr().out

def test_load_style_reads_devanagari(tmp_path): ...  # a different "devanagari" gap list is used

def test_sheet_words_devanagari(tmp_path):
    ws = sheet_words(tmp_path, "devanagari")
    assert len(ws) == 20 and all(text_script(w) == "devanagari" for w in ws)
```

- [ ] **Step 2: Run them** — `uv run pytest tests/model/test_render.py tests/model/test_write.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement**, then run `uv run pytest -q`. Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add hw/model/render.py hw/model/write.py hw/__main__.py tests/model/
git commit -m "feat(hindi): Hindi style and calibration, English values until Hindi pages exist"
```

---

### Task 5: Hindi strike-outs

**Files:**
- Modify: `hw/model/strike.py`, `hw/__main__.py` (`cmd_page`: corpus path and `Drafts.train` script)
- Test: `tests/model/test_strike.py`

**Interfaces:**
- Consumes: `VOCABS` (Task 1), `units` (existing), `text_script` (Task 3).
- Produces: `Drafts.train(text: str, script: str = "roman")`. For Devanagari, words must be all Devanagari letters and in `VOCABS["devanagari"]`.
- Produces: `matra_slip(word: str, rng) -> str | None`. It makes one of these changes, picked at random from those the word allows: swap ि↔ी, swap ु↔ू, remove ं or ँ, or add ं after the last akshara. It returns `None` when no change is possible.
- `Drafts.draft` for Devanagari with `n == 1`: first try `matra_slip(real[0])` with probability `SLIP_SHARE = 0.5`. Use corpus drafts when the slip is `None` or is not tried. The capital-letter step runs only for Roman.
- `pick_shape(style, rng, word, script="roman")` counts `len(units(word))` for Devanagari against `Z_MAX_LETTERS`.
- `cmd_page` uses `data/corpus/{script}.txt` and, if it exists, `data/corpus/{script}-stories.txt` (Task 6) for the drafts.

- [ ] **Step 1: Write the failing tests**

```python
def test_matra_slip():
    rng = np.random.default_rng(0)
    assert {matra_slip("किताब", np.random.default_rng(s)) for s in range(30)} >= {"कीताब"}
    assert matra_slip("घर", rng) in {"घरं", None}
    assert matra_slip("", rng) is None

def test_hindi_drafts_fall_back(): # drafts for "घर" with SLIP_SHARE forced to 1 still return a Devanagari word
def test_hindi_z_counts_aksharas(): # "विद्यार्थियों" (5 aksharas) may get z; a 7-akshara word gets "single"
def test_hindi_page_gets_min_strikes(): # plan_edits on 40 Hindi tokens, strike_rate 0 → at least MIN_PER_PAGE events
```

- [ ] **Step 2: Run them** — `uv run pytest tests/model/test_strike.py -q`. Expected: FAIL on `matra_slip`.

- [ ] **Step 3: Implement**, then run `uv run pytest -q`. Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add hw/model/strike.py hw/__main__.py tests/model/test_strike.py
git commit -m "feat(hindi): Hindi strike-outs with matra slips"
```

---

### Task 6: Everyday Hindi text from Wikisource

**Files:**
- Modify: `hw/corpus.py`, `hw/__main__.py` (new `corpus-stories` command, `rebuild_prompts`)
- Test: `tests/test_corpus.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `fetch_wikisource(titles: list[str], get=requests_get) -> str`. It calls `https://hi.wikisource.org/w/api.php` with `action=parse&prop=text&formatversion=2` for each title. It removes HTML tags, references and `[सम्पादन]` marks, and keeps paragraphs with at least 80% Devanagari letters.
- Produces: `story_titles(get=requests_get, limit=60) -> list[str]`. It gets the links in the main namespace from the page `लेखक:प्रेमचंद` (`action=query&prop=links&plnamespace=0`). Before you write the code, check the page name with one API call. If the page has no links, use `श्रेणी:प्रेमचंद` with `list=categorymembers`.
- Produces: `uv run python -m hw corpus-stories` → `data/corpus/devanagari-stories.txt`. It prints the character count.
- `rebuild_prompts` adds `{s}-stories.txt` to `texts[s]` when that file exists.

- [ ] **Step 1: Write the failing tests** with a fake `get`. A parse reply with HTML, a `<sup>` reference and a mostly English paragraph gives only the Hindi paragraph text. A links reply gives the titles. `rebuild_prompts` with a stories file makes at least one prompt whose words come only from the stories file.

- [ ] **Step 2: Run them** — `uv run pytest tests/test_corpus.py tests/test_cli.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement**, then run `uv run pytest -q`. Expected: all pass.

- [ ] **Step 4: Fetch the real text**

Run: `uv run python -m hw corpus-stories`
Expected: more than 300,000 characters. Read 3 random paragraphs and check that they are clean Hindi prose.

- [ ] **Step 5: Commit**

```bash
git add hw/corpus.py hw/__main__.py tests/test_corpus.py tests/test_cli.py
git commit -m "feat(hindi): everyday Hindi prompts from Premchand on Wikisource"
```

---

### Task 7: Hindi prompts ready for the iPad

**Files:** none (a run and a check)

- [ ] **Step 1: Build the Hindi prompt list**

Run: `uv run python -m hw prompts --scripts devanagari`
Expected: a prompt count. The 14 written Devanagari prompts are not in the list. This replaces the English list in `collector/prompts.json`. The English collection is done, and `hw prompts --scripts roman` makes the English list again.

- [ ] **Step 2: Check the coverage report**

Run: `uv run python -m hw coverage`
Expected: a Devanagari section that shows aksharas, pairs and triplets. Record the numbers in the ledger as the starting point.

- [ ] **Step 3: Final suite**

Run: `uv run pytest -q`
Expected: all pass, including `tests/test_english_unchanged.py`.

---

## After the owner's data (not part of this run)

These steps need the owner. They are here so that the order is clear:

1. Stop the English server that is running now. Then the owner writes about 1,000 Hindi prompts with `uv run python -m hw serve`. The server reads the scripts from `collector/prompts.json`, which Task 7 made Devanagari only.
2. The owner scans and labels more than 6 Hindi pages: `hw notebook import --script devanagari`, then `hw label`, then `hw notebook stats`.
3. Check the x-height and baseline on 3 Hindi pages by eye. Change `hw/notebook/measure.py` for Devanagari only if they are wrong (spec 5.2).
4. Train model H: `hw model train --stage finetune --script devanagari`. Then run `hw model calibrate --script devanagari` and `hw model sheet --script devanagari`. The sheet must report 0 failed tries.
5. Run the Hindi blind test with readers of Hindi.
