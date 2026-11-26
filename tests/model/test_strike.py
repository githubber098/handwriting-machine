import time
from pathlib import Path

import numpy as np
import pytest

from hw.model.render import Style, Word
from hw.model.strike import Drafts, plan_edits, strike

CORPUS = "the cat sat. the cat ran. a dog sat on the mat. the dog ran to the cat."


def style(rate):
    return Style(thickness=np.array([0.05]), gap=np.array([0.5]), baseline_offset=np.array([0.0]),
                 ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0, strike_rate=rate,
                 strike_shapes={"single": 8, "double": 3, "scribble": 5})


def test_draft_is_never_the_real_words():
    d = Drafts.train(CORPUS)
    for seed in range(200):
        out = d.draft(["the"], ["cat"], 1, np.random.default_rng(seed))
        assert out is not None and out != ["cat"]


def test_unknown_context_still_gives_a_draft():
    out = Drafts.train(CORPUS).draft(["zzz", "qqq"], ["sat"], 1, np.random.default_rng(0))
    assert len(out) == 1 and out[0] in CORPUS.split(" ") + [w.strip(".") for w in CORPUS.split()]


def test_draft_keeps_the_capital():
    d = Drafts.train(CORPUS)
    for seed in range(20):
        assert d.draft(["ran."], ["The"], 2, np.random.default_rng(seed))[0][0].isupper()


def test_draft_compares_words_without_punctuation():
    d = Drafts.train("one two. one two. one three.")
    for seed in range(50):
        assert d.draft(["one"], ["two."], 1, np.random.default_rng(seed)) == ["three"]


def test_strike_adds_strokes_over_the_word():
    word = Word([np.array([[0, 0], [1.0, -0.4], [2.0, 0]])], [0.05])
    rng = np.random.default_rng(0)
    for shape, n in (("single", 1), ("double", 2), ("scribble", 1)):
        out = strike(word, shape, rng)
        new = out.strokes[1:]
        assert len(new) == n and len(out.widths) == 1 + n and out.widths[-1] == 0.05
        xs = np.concatenate(new)[:, 0]
        assert xs.min() <= 0.0 and xs.max() >= 2.0
        assert np.concatenate(new)[:, 1].max() <= 0.0 + 1e-9


def test_event_rate_and_kinds():
    out = plan_edits(["model"] * 20000, style(0.014), Drafts.train(CORPUS), np.random.default_rng(0), on=True)
    events = [t for t in out if isinstance(t, tuple)]
    assert 0.010 <= len(events) / 20000 <= 0.018
    assert {e[0] for e in events} == {"above", "delete", "start"}
    assert [t for t in out if isinstance(t, str)] == ["model"] * 20000


def test_above_never_takes_words_across_a_new_line():
    words = (["model", None] * 5000)
    out = plan_edits(words, style(0.05), Drafts.train(CORPUS), np.random.default_rng(0), on=True)
    for i, t in enumerate(out):
        if isinstance(t, tuple) and t[0] == "above":
            assert all(isinstance(x, str) for x in out[i + 1:i + 1 + t[2]])


def test_strikes_off():
    words = ["a", "b", None, "c"]
    assert plan_edits(words, style(1.0), Drafts.train(CORPUS), np.random.default_rng(0), on=False) == words


def test_training_is_fast():
    f = Path(__file__).resolve().parents[2] / "data/corpus/roman.txt"
    if not f.exists():
        pytest.skip("no corpus")
    text = f.read_text(encoding="utf-8")
    t = time.perf_counter()
    Drafts.train(text)
    assert time.perf_counter() - t < 1.0


def test_words_under_an_above_event_get_no_event_of_their_own():
    # The real words that go above a struck draft are taken by that event; an event between them broke hw page.
    for seed in range(50):
        out = plan_edits(["model"] * 200, style(0.5), Drafts.train(CORPUS), np.random.default_rng(seed), on=True)
        for i, t in enumerate(out):
            if isinstance(t, tuple) and t[0] == "above":
                assert all(isinstance(x, str) for x in out[i + 1:i + 1 + t[2]])


def _tall_word():
    """A word with its letters from y = 0 to -0.2 and one tall ascender to -0.6."""
    xs = np.linspace(0, 2, 40)
    body = np.column_stack([xs, -0.1 + 0.1 * np.sin(xs * 20)])
    return Word([body, np.array([[1.0, 0], [1.0, -0.6]])], [0.05, 0.05])


def test_strike_line_goes_through_the_middle_of_the_letters():
    # Strikes at a fixed height ran along the top of the owner's letters (2026-11-26).
    for seed in range(20):
        for shape in ("single", "double"):
            word = _tall_word()
            mid = np.median(np.concatenate(word.strokes)[:, 1])
            new = strike(word, shape, np.random.default_rng(seed)).strokes[2:]
            assert abs(np.mean([s[:, 1].mean() for s in new]) - mid) <= 0.05
            assert all(-0.2 <= s[:, 1].mean() <= 0.0 for s in new)


def test_scribble_is_dense_and_covers_the_letters():
    # A scribble with 6 to 10 turns looked like the letters "MMW" (2026-11-26).
    out = strike(_tall_word(), "scribble", np.random.default_rng(0)).strokes[2:]
    [s] = out
    turns = (np.diff(np.sign(np.diff(s[:, 1]))) != 0).sum()
    assert turns >= 2.0 / 0.06
    assert s[:, 1].min() >= -0.35 and s[:, 1].max() <= 0.05
