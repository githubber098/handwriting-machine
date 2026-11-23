# Plan 3 of 6: Learned stroke model A — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The owner types a Roman word and gets a PNG of a pen path that the model wrote in the owner's iPad hand.

**Architecture:** A subpackage `hw/model/` turns pen data into offset sequences, and trains a Graves-style synthesis network on them. The network has 3 LSTM layers, a Gaussian attention window over the text, and a mixture-density output. Training has two stages: first on the public IAM-OnDB pen data (owner's decision, 2026-11-23), then on the owner's iPad samples. A `write` command samples a pen path and draws it with a constant thickness. Size, slant, thickness and ink adaptation to the notebook stats are Plan 4 (spec 6.2–6.3), not this plan.

**Tech Stack:** Python 3.12, uv, pytest, numpy, PyTorch (MPS or CPU, chosen by a speed test), `opencv-python-headless` for drawing.

**Spec:** `docs/superpowers/specs/2026-11-20-handwriting-model-design.md` (sections 1, 3, 4.1, 6.1 A, 10 "Public data is allowed")

## Global Constraints

- Free tools only. No paid APIs. No sudo: add PyTorch with `uv add torch`.
- M1 MacBook Air, 8 GB, no fan. The model has a few million parameters (spec 3): the default sizes must give fewer than 5 000 000.
- Training saves checkpoints and resumes after a stop (spec 3). A checkpoint loads on CPU, MPS and CUDA, so a free Colab or Kaggle GPU can run the same command (spec 3).
- Roman only in this plan. Use the script string `roman`.
- Keep the stroke order exactly as recorded. Late touch-up strokes stay in their real place (spec 1). Do not sort, merge or remove strokes.
- All lengths are in ruled-line pitch units (pitch = 1.0), as in Plan 2.
- IAM-OnDB has restrictive use terms. Read them on the dataset site before use. If a competition forbids public data, retrain on the owner's data only (spec 10).
- `data/iam/` and `data/model/` are in `.gitignore`. No IAM file or model file goes into git.
- Docs, CLI text and code comments use ASD-STE100 Simplified Technical English.

## Review Focus

1. **Single-point strokes (i-dots, full stops).** Expected: the duplicate-point filter keeps them, so the model learns to put dots on i and j. (Task 1 test `test_dots_survive`.)
2. **A character that is not in the vocab** (`café`, `₹`, a curly quote). Expected: `write` stops with an error that names the character. It must not drop it silently. (Task 1 test `test_unknown_char_is_named`.)
3. **Generation that does not stop.** Expected: generation ends when the attention passes the last character, or at a step limit of 60 points per character. (Task 4 test `test_generation_always_ends`.)
4. **A stop during training** (Ctrl-C, the laptop sleeps, the lid closes). Expected: the next run continues from the last checkpoint at the same step. A stop during a save never leaves a broken checkpoint. (Task 3 test `test_resume_continues_same_step`.)
5. **Leakage between train and validation.** Expected: the split is by `prompt_id`, so the same prompt never is in both sets. (Task 1 test `test_split_by_prompt`.)

## Owner action (start now, in parallel with Tasks 1–4)

1. Go to the IAM On-Line Handwriting Database site (search "IAM On-Line Handwriting Database" ; it is at the FKI group site).
2. Read the use terms. Register a free account.
3. Download the line stroke files and the ASCII transcription files.
4. Put the downloaded archives in `data/iam/` in this project. Do not unpack them.

Task 5 starts only when these files are there.

---

### Task 1: Pen data to offset sequences

**Files:**
- Create: `hw/model/__init__.py` (empty), `hw/model/strokes.py`, `hw/model/data.py`
- Modify: `.gitignore` (add `data/iam/` and `data/model/`), `pyproject.toml` (through `uv add torch`)
- Test: `tests/model/__init__.py`, `tests/model/test_strokes.py`, `tests/model/test_data.py`

**Interfaces:**
- Consumes: `hw.sessions.load_sessions(folder) -> list[Sample]` (fields `prompt_id`, `text`, `script`, `kind`, `strokes`, `line_pitch`, `lines_y`).
- Produces:
  - `strokes.MIN_STEP = 0.03` (pitch units)
  - `strokes.simplify(strokes: list[np.ndarray]) -> list[np.ndarray]` — each array is (n, 2) x, y
  - `strokes.to_offsets(strokes: list[np.ndarray]) -> np.ndarray` — (N, 3) float32 `[dx, dy, end]`; row 0 is `[0, 0, end]`; `end = 1` on the last point of each stroke
  - `strokes.from_offsets(off: np.ndarray) -> list[np.ndarray]`
  - `data.VOCAB: str`, `data.encode(text: str) -> np.ndarray` (int64, index 0 is padding), `data.VocabError(ValueError)`
  - `data.Item(text: str, offsets: np.ndarray, key: str)` (dataclass; `key` is the `prompt_id` or the IAM line id)
  - `data.owner_items(sessions: Path) -> list[Item]`
  - `data.split(items: list[Item], val_share: float) -> tuple[list[Item], list[Item]]`

- [ ] **Step 1: Add the dependency and the ignore lines.** Run `uv add torch`. Add `data/iam/` and `data/model/` to `.gitignore`.

- [ ] **Step 2: Write the failing tests**

```python
# tests/model/test_strokes.py
def test_duplicates_go_and_order_stays():
    a = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [2, 0]], float)
    b = np.array([[5, 5], [5, 6]], float)            # a later touch-up stroke
    out = simplify([a, b])
    assert [len(s) for s in out] == [3, 2] and out[1][0].tolist() == [5, 5]

def test_dots_survive():
    dot = np.array([[3, 3], [3, 3], [3, 3]], float)
    assert [len(s) for s in simplify([dot])] == [1]

def test_close_points_are_dropped_but_stroke_ends_stay():
    s = np.array([[0, 0], [0.01, 0], [0.02, 0], [0.5, 0], [0.51, 0]], float)
    assert simplify([s])[0].tolist() == [[0, 0], [0.5, 0], [0.51, 0]]

def test_offsets_round_trip():
    strokes = [np.array([[0, 0], [1, 0]], float), np.array([[3, 3]], float)]
    off = to_offsets(strokes)
    assert off.shape == (3, 3) and off[:, 2].tolist() == [0, 1, 1] and off[0, :2].tolist() == [0, 0]
    back = from_offsets(off)
    assert [b.tolist() for b in back] == [[[0, 0], [1, 0]], [[3, 3]]]
```

```python
# tests/model/test_data.py
def test_unknown_char_is_named():
    with pytest.raises(VocabError, match="é"):
        encode("café")

def test_encode_has_no_padding_index():
    assert 0 not in encode("Hello, 42!").tolist()

def test_owner_items_skip_free_and_two_line_samples(tmp_path):
    # one session file with: a word (kept), a "free" sample, and a sentence whose y range is 2 pitches
    ...
    items = owner_items(tmp_path)
    assert [i.text for i in items] == ["the"]
    assert abs(np.abs(items[0].offsets[:, :2]).max() - 0.5) < 1e-6  # 30 px at pitch 60 is 0.5

def test_split_by_prompt():
    items = [Item("a", np.zeros((1, 3), np.float32), k) for k in ["p1", "p1", "p2", "p3"] * 10]
    tr, va = split(items, 0.3)
    assert not {i.key for i in tr} & {i.key for i in va} and va

def test_all_owner_texts_encode():
    folder = ROOT / "data/sessions"
    if not folder.exists():
        pytest.skip("no owner sessions on this machine")
    for i in owner_items(folder):
        encode(i.text)
```

- [ ] **Step 3: Run the tests.** Run `uv run pytest tests/model -q`. Expected: FAIL (`hw.model` does not exist).

- [ ] **Step 4: Implement `hw/model/strokes.py` and `hw/model/data.py`.**
  - `simplify`: in each stroke, keep a point only when it is at least `MIN_STEP` from the last kept point. Always keep the first and the last point of a stroke. A stroke whose points are all equal becomes one point.
  - `VOCAB = " !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"`. `encode` gives `VOCAB.index(c) + 1`. `VocabError` names every character that is not in `VOCAB`.
  - `owner_items`: keep `script == "roman"` and `kind != "free"`. Divide x and y by `line_pitch`. Skip a sample when its y range is more than 1.6 pitch (it covers 2 lines). Run `simplify`, then `to_offsets`. `key = prompt_id`.
  - `split`: a key goes to validation when `int(sha1(key).hexdigest(), 16) % 1000 < val_share * 1000`. The split does not change from run to run.

- [ ] **Step 5: Run the tests.** Run `uv run pytest -q`. Expected: all pass, including the old 88 tests.

- [ ] **Step 6: Commit.** `git add -A hw/model tests/model .gitignore pyproject.toml uv.lock && git commit -m "feat(model): pen data to offset sequences"`

---

### Task 2: The synthesis network and its loss

**Files:**
- Create: `hw/model/net.py`
- Test: `tests/model/test_net.py`

**Interfaces:**
- Consumes: `data.VOCAB`.
- Produces:
  - `net.Synthesis(vocab: int, hidden: int = 400, k: int = 10, m: int = 20)` (`torch.nn.Module`)
  - `Synthesis.forward(x: Tensor[B,T,3], text: Tensor[B,U] long, text_mask: Tensor[B,U] bool) -> Out` where `Out` holds `e[B,T]`, `pi, mu_x, mu_y, sigma_x, sigma_y, rho` each `[B,T,m]`, and `phi[B,T,U+1]`
  - `Synthesis.step(x: Tensor[B,3], state, text, text_mask) -> tuple[Out, state]` (one timestep, for sampling)
  - `net.loss(out: Out, target: Tensor[B,T,3], mask: Tensor[B,T] bool) -> Tensor` (scalar, mean per valid point)

- [ ] **Step 1: Write the failing tests**

```python
def test_default_size_is_a_few_million():
    n = sum(p.numel() for p in Synthesis(len(VOCAB) + 1).parameters())
    assert 2_000_000 < n < 5_000_000

def test_shapes_and_finite_loss():
    net = Synthesis(10, hidden=16, k=2, m=3)
    x = torch.randn(2, 7, 3); text = torch.tensor([[1, 2, 3], [4, 5, 0]])
    out = net(x, text, text != 0)
    assert out.pi.shape == (2, 7, 3) and out.phi.shape == (2, 7, 4)
    assert torch.isfinite(loss(out, x, torch.ones(2, 7, dtype=torch.bool)))

def test_step_matches_forward():
    # running step() T times gives the same outputs as forward() on the same input
    ...

def test_padding_does_not_change_loss():
    # the same sequence with 5 padded points at the end and mask False there gives the same loss
    ...

def test_tiny_net_overfits_one_word():
    # 300 Adam steps (lr 1e-2) on one offset sequence: the loss falls by more than half
    ...
```

- [ ] **Step 2: Run the tests.** Run `uv run pytest tests/model/test_net.py -q`. Expected: FAIL (no `hw.model.net`).

- [ ] **Step 3: Implement `hw/model/net.py`.** Layer 1 is an `LSTMCell` in a loop over time, because the attention window needs its output at each step. Layers 2 and 3 are full-sequence `nn.LSTM` layers that run after the loop, because their inputs are known when the loop ends. The formulas that the signatures do not fix:

```text
layer 1 input:   [x_t, w_{t-1}]                     layers 2, 3 input: [x_t, h_{l-1,t}, w_t]
window:          (â, b̂, k̂) = W h1_t + b             (3k values; the bias of k̂ starts at -2.5)
                 α = exp(â), β = exp(b̂), κ_t = κ_{t-1} + exp(k̂)
                 φ(t,u) = Σ_k α_k exp(-β_k (κ_k - u)²)   for u = 1 .. U+1 (U+1 is one place past the end)
                 w_t = Σ_{u≤U} φ(t,u) · onehot(c_u)       (masked text places give 0)
output:          y_t = W [h1, h2, h3] + b → ê, π̂, μx, μy, σ̂x, σ̂y, ρ̂   (1 + 6m values)
                 e = sigmoid(ê), π = softmax(π̂), σ = exp(σ̂), ρ = tanh(ρ̂)
loss per point:  -logsumexp_j( log π_j + log N2(x_{t+1} | μ_j, σ_j, ρ_j) )
                 - (end·log e + (1-end)·log(1-e))
```

The target for step t is the input at step t+1. Compute the mixture term in log space.

- [ ] **Step 4: Run the tests.** Run `uv run pytest tests/model -q`. Expected: PASS.

- [ ] **Step 5: Commit.** `git commit -m "feat(model): synthesis network with attention window and mixture loss"`

---

### Task 3: Training with checkpoints, resume and a speed test

**Files:**
- Create: `hw/model/train.py`
- Modify: `hw/__main__.py` (add `model train` and `model speed`)
- Test: `tests/model/test_train.py`

**Interfaces:**
- Consumes: `data.Item`, `data.split`, `data.encode`, `net.Synthesis`, `net.loss`.
- Produces:
  - `train.Config(lr: float, batch: int, steps: int, val_every: int, save_every: int, patience: int | None, sizes: dict)` (dataclass)
  - `train.PRETRAIN = Config(lr=1e-3, batch=32, steps=20_000, val_every=500, save_every=200, patience=None, sizes={})`
  - `train.FINETUNE = Config(lr=1e-4, batch=16, steps=3_000, val_every=50, save_every=50, patience=10, sizes={})`
  - `train.run(items: list[Item], ckpt: Path, cfg: Config, device: str, init: Path | None = None) -> dict` — returns `{"step": int, "val_loss": float, "best_val_loss": float}`
  - `train.load_model(ckpt: Path, device: str = "cpu") -> tuple[Synthesis, dict]` — the dict holds `norm` (mean and std of dx, dy)
  - `train.pick_device(items, sizes) -> str` — times 5 real batches on `cpu` and on `mps` and returns the faster one
  - CLI: `uv run python -m hw model train --stage pretrain|finetune [--steps N] [--device auto|cpu|mps|cuda]`, `uv run python -m hw model speed`

- [ ] **Step 1: Write the failing tests** (a tiny net on CPU; each test runs in seconds)

```python
def test_resume_continues_same_step(tmp_path):
    cfg = replace(FINETUNE, steps=6, save_every=3, val_every=3, sizes=TINY)
    run(ITEMS, tmp_path / "a.ckpt", replace(cfg, steps=3), "cpu")
    r = run(ITEMS, tmp_path / "a.ckpt", cfg, "cpu")       # continues at step 3
    full = run(ITEMS, tmp_path / "b.ckpt", cfg, "cpu")    # one run of 6 steps
    assert r["step"] == 6 and abs(r["val_loss"] - full["val_loss"]) < 1e-5

def test_save_is_atomic(tmp_path, monkeypatch):
    # make torch.save fail half-way: the old checkpoint file is still there and loads
    ...

def test_finetune_starts_from_init_and_keeps_best(tmp_path):
    # run(init=pretrained.ckpt) loads its weights and norm; the saved checkpoint is the best val step
    ...

def test_checkpoint_loads_on_cpu(tmp_path):
    # load_model(..., "cpu") works for a file saved from any device (map_location)
    ...
```

- [ ] **Step 2: Run the tests.** Run `uv run pytest tests/model/test_train.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement `hw/model/train.py`.**
  - Normalize dx and dy by their mean and std on the train set. Store `norm` in the checkpoint. A fine-tune keeps the `norm` and the `sizes` of its `init` checkpoint.
  - Batches: sort the train items by length into buckets, and shuffle with a seeded generator. Store the RNG state and the data position in the checkpoint, so a resume gives the same batches.
  - Adam, `clip_grad_norm_(params, 10.0)`.
  - Save to `<ckpt>.tmp`, then `os.replace` to `<ckpt>`. Save the model, optimizer, step, RNG state, `norm`, `sizes`, `best_val_loss`. Keep the best-validation weights in `<ckpt stem>.best.ckpt`.
  - Ctrl-C saves a checkpoint, then stops.
  - Early stop (fine-tune only): stop when the validation loss does not improve for `patience` validations.
  - Print one line per validation: step, train loss, validation loss, seconds per step.
  - Checkpoints: `data/model/pretrain.ckpt` and `data/model/finetune.ckpt`. The fine-tune `init` is `data/model/pretrain.best.ckpt`.

- [ ] **Step 4: Run the tests.** Run `uv run pytest -q`. Expected: PASS.

- [ ] **Step 5: Speed gate.** Run `uv run python -m hw model speed` with the owner items and the default sizes. Expected: it prints the seconds per step for `cpu` and `mps`, and the faster device. Write both numbers in the ledger. `--device auto` uses `pick_device`.

- [ ] **Step 6: Commit.** `git commit -m "feat(model): training with resumable checkpoints and a device speed test"`

---

### Task 4: Write a word

**Files:**
- Create: `hw/model/write.py`
- Modify: `hw/__main__.py` (add `write` and `model sheet`)
- Test: `tests/model/test_write.py`

**Interfaces:**
- Consumes: `train.load_model`, `Synthesis.step`, `data.encode`, `strokes.from_offsets`.
- Produces:
  - `write.MAX_POINTS_PER_CHAR = 60`
  - `write.generate(net, norm: dict, text: str, bias: float = 1.0, seed: int | None = None) -> np.ndarray` — (N, 3) offsets in pitch units
  - `write.draw(strokes: list[np.ndarray], pitch_px: int = 52, thick_px: int = 4) -> np.ndarray` — BGR image, blue ink (BGR `(140, 60, 30)`) on white, with one grey ruled line under the word
  - CLI: `uv run python -m hw write "word" --out word.png [--bias 1.0] [--seed N] [--ckpt PATH]`
  - CLI: `uv run python -m hw model sheet --out sheet.png` — the 20 words in `write.SHEET_WORDS`, 3 tries each, in a grid

- [ ] **Step 1: Write the failing tests**

```python
def test_generation_always_ends():
    net = Synthesis(len(VOCAB) + 1, hidden=8, k=2, m=2)       # untrained
    off = generate(net, NORM, "hello", seed=0)
    assert 1 <= len(off) <= MAX_POINTS_PER_CHAR * 5

def test_same_seed_same_path():
    assert np.array_equal(generate(NET, NORM, "ab", seed=3), generate(NET, NORM, "ab", seed=3))

def test_unknown_char_stops_before_generation():
    with pytest.raises(VocabError, match="₹"):
        generate(NET, NORM, "₹5")

def test_draw_puts_ink_where_the_path_is():
    img = draw([np.array([[0, 0], [1, 0]], float)], pitch_px=50, thick_px=4)
    blue = (img[:, :, 0] > 120) & (img[:, :, 2] < 80)
    assert 45 <= blue.any(axis=0).sum() <= 60
```

- [ ] **Step 2: Run the tests.** Run `uv run pytest tests/model/test_write.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement `hw/model/write.py`.**
  - Sampling with bias b (Graves 2013, section 5.4): `π = softmax(π̂ · (1 + b))`, `σ = exp(σ̂ - b)`. Sample the end flag from `e`.
  - Stop when `φ(t, U+1)` is larger than every `φ(t, u ≤ U)`, or at `MAX_POINTS_PER_CHAR · len(text)` points.
  - Undo `norm` before returning.
  - `draw`: put the lowest 20% of the path on the ruled line. Draw each stroke with `cv2.polylines`, anti-aliased. A one-point stroke is a filled circle.
  - `SHEET_WORDS`: 20 common English words that are not in the text of any owner sample. Choose them with a test that checks this against `data/sessions` (skip the test when that folder is missing).

- [ ] **Step 4: Run the tests.** Run `uv run pytest -q`. Expected: PASS.

- [ ] **Step 5: Commit.** `git commit -m "feat(model): write a word as a pen-path PNG"`

---

### Task 5: Read IAM-OnDB

**Files:**
- Create: `hw/model/iam.py`, `tests/model/fixtures/iam/` (a small hand-made archive in the real layout)
- Modify: `hw/__main__.py` (add `model prep-iam`)
- Test: `tests/model/test_iam.py`

**Interfaces:**
- Consumes: `strokes.simplify`, `strokes.to_offsets`, `data.Item`, `data.encode`, `data.owner_items`.
- Produces:
  - `iam.load(src: Path) -> list[tuple[str, str, list[np.ndarray]]]` — (line id, text, strokes in file units)
  - `iam.prep(src: Path, out: Path, sessions: Path) -> dict` — writes `out` (an `.npz` with `points`, `starts`, `texts`, `keys`, `scale`; no pickle) and returns counts `{"lines", "skipped_vocab", "skipped_long"}`
  - `iam.items(npz: Path) -> list[Item]`
  - CLI: `uv run python -m hw model prep-iam` (reads `data/iam/`, writes `data/model/iam.npz`)

- [ ] **Step 1: Inspect the real files (no code yet).** Do not write the parser from memory. Run `tar -tzf` on each archive in `data/iam/` and record in the ledger:
  1. The path of one stroke file and the path of its transcription file.
  2. How a stroke file names its line, and how that maps to one text line in the transcription file.
  3. The XML element and attribute names for strokes and points.
  4. The y direction: draw one line with `write.draw` and look at it. If the text is upside down, the loader must flip y.

- [ ] **Step 2: Make the fixture.** Copy the real layout into `tests/model/fixtures/iam/` with 2 short hand-made lines (a few points each, made-up text). Do not copy real IAM data into the repository.

- [ ] **Step 3: Write the failing tests**

```python
def test_load_matches_strokes_to_text():
    lines = load(FIXTURE)
    assert [(k, t) for k, t, _ in lines] == EXPECTED_IDS_AND_TEXTS   # from the fixture
    assert all(s.ndim == 2 and s.shape[1] == 2 for _, _, st in lines for s in st)

def test_prep_scales_to_owner_units_and_skips_bad_lines(tmp_path):
    # the fixture holds one line with "é": it is skipped and counted
    counts = prep(FIXTURE, tmp_path / "iam.npz", OWNER_FIXTURE)
    assert counts["skipped_vocab"] == 1
    its = items(tmp_path / "iam.npz")
    assert all(encode(i.text) is not None for i in its)
```

- [ ] **Step 4: Run the tests.** Run `uv run pytest tests/model/test_iam.py -q`. Expected: FAIL.

- [ ] **Step 5: Implement `hw/model/iam.py`.**
  - Read the archives with `tarfile` directly. Do not unpack them to disk.
  - Scale: owner data is in pitch units. For each IAM line, take the 10–90 percentile y range. Multiply the line so that this range equals the median 10–90 percentile y range of the owner word samples in pitch units. Store that owner median as `scale` in the `.npz`.
  - Then `simplify` and `to_offsets`. Skip a line with a character outside `VOCAB` (count it in `skipped_vocab`). Skip a line with more than 1 500 points after `simplify` (count it in `skipped_long`).

- [ ] **Step 6: Run the tests, then the real prep.** Run `uv run pytest -q`, then `uv run python -m hw model prep-iam`. Expected: PASS, and the prep prints the counts. Most lines must be kept: if `skipped_vocab` is more than 5% of the lines, add the missing common characters to `VOCAB` and ledger a ruling.

- [ ] **Step 7: Commit.** `git commit -m "feat(model): read IAM-OnDB into offset sequences"`

---

### Task 6: Train, fine-tune and check

**Files:**
- Modify: `README.md` (a "Model" section: the owner action, the commands, the run times measured here)

This task runs the real training. Each run is long: run it in the background and resume after a stop.

- [ ] **Step 1: Pretrain.** Run `uv run python -m hw model train --stage pretrain --device auto` in the background. Ledger the seconds per step. Expected: the validation loss falls and then stays level. If one step takes more than 2 seconds, ledger the estimated total time and tell the owner the Colab option: copy `data/model/iam.npz`, run the same command with `--device cuda`, and copy `pretrain.ckpt` back.

- [ ] **Step 2: Fine-tune.** Run `uv run python -m hw model train --stage finetune --device auto`. Expected: early stop before 3 000 steps.

- [ ] **Step 3: The acceptance gate.** All of these must be true, with the numbers in the ledger:
  1. The owner validation loss of `finetune.best.ckpt` is lower than that of `pretrain.best.ckpt`. Measure both on the same owner validation items.
  2. `uv run python -m hw model sheet --out data/model/sheet.png` finishes. Every word of the 60 tries stops by the attention rule, not by the step limit.
  3. Send `data/model/sheet.png` to the owner. The owner says if the words are readable and look like the iPad hand. Record the answer.

- [ ] **Step 4: Update the README and commit.** `git commit -m "docs(model): train and write commands"`
