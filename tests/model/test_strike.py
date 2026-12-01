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
    for shape, n in (("single", 1), ("double", 2), ("z", 1)):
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
            assert abs(np.mean([s[:, 1].mean() for s in new]) - mid) <= 0.07  # offset 0.03 + bow; letters are 0.2 tall
            assert all(-0.2 <= s[:, 1].mean() <= 0.0 for s in new)


def test_scribbles_become_z_cuts():
    # The owner's scribble tags were pointers and dashes; the owner wants a z-shaped double cut (2026-11-26).
    from hw.model.strike import pick_shape
    shapes = {pick_shape(style(0.0), np.random.default_rng(s)) for s in range(200)}
    assert shapes == {"single", "double", "z"}


def test_z_cuts_vary_and_are_not_neat():
    # The owner: z cuts looked too neat; vary length, direction and tilt (2026-11-26).
    word = _tall_word()
    dirs, gaps, ends = set(), [], []
    for seed in range(40):
        [z] = strike(word, "z", np.random.default_rng(seed)).strokes[2:]
        assert len(z) > 4  # wobbly lines, not 4 corners
        assert z[:, 0].min() <= 0.05 and z[:, 0].max() >= 1.95
        dirs.add(bool(z[0, 0] < z[-1, 0]))
        top, bottom = z[: len(z) // 3, 1].mean(), z[-(len(z) // 3):, 1].mean()
        gaps.append(bottom - top)
        ends.append(z[:, 0].max())
    assert dirs == {True, False}
    assert min(gaps) > 0.05 and np.ptp(gaps) > 0.04 and np.ptp(ends) > 0.05


def test_at_least_two_strike_outs_per_page():
    from hw.model.strike import MIN_PER_PAGE, PAGE_WORDS
    for n in (256, 2 * PAGE_WORDS):
        out = plan_edits(["model"] * n, style(0.0), Drafts.train(CORPUS), np.random.default_rng(0), on=True)
        assert sum(isinstance(t, tuple) for t in out) >= MIN_PER_PAGE * -(-n // PAGE_WORDS)


def test_drafts_are_letters_only():
    d = Drafts.train("the 41st cat sat. the 41st dog ran.")
    for seed in range(50):
        assert all(w.isalpha() for w in d.draft(["the"], ["cat"], 1, np.random.default_rng(seed)))


def test_cut_lines_bend_like_a_hand():
    # Owner (2026-11-27): single and z cuts were too straight.
    from hw.model.strike import _line
    bends = []
    for seed in range(30):
        p = _line(0.0, 2.0, -0.1, -0.1, np.random.default_rng(seed))
        assert len(p) >= 10
        bends.append(np.ptp(p[:, 1]))
    assert np.median(bends) >= 0.03 and max(bends) <= 0.15


def test_z_cuts_only_on_short_words():
    # Owner (2026-11-27): z cuts only on words of at most 6 letters; longer words get a single cut.
    from hw.model.strike import Z_MAX_LETTERS, pick_shape
    long_shapes = {pick_shape(style(0.0), np.random.default_rng(s), "aforementioned") for s in range(200)}
    assert "z" not in long_shapes and "single" in long_shapes
    assert "z" in {pick_shape(style(0.0), np.random.default_rng(s), "a" * Z_MAX_LETTERS) for s in range(200)}


def test_single_cuts_rise_to_the_right():
    # Owner (2026-11-27): the owner's single cuts rise to the right (notebook median 2 degrees, up to 16).
    word = _tall_word()
    for seed in range(50):
        [cut] = strike(word, "single", np.random.default_rng(seed)).strokes[2:]
        rise = np.degrees(np.arctan2(cut[0, 1] - cut[-1, 1], cut[-1, 0] - cut[0, 0]))  # y points down
        assert -1.5 <= rise <= 9.5


HINDI = "मैं घर गया। वह घर पर था। मैं किताब पढ़ता हूँ। वह किताब लाया। हम घर पर किताब पढ़ते हैं।"


def test_matra_slip():
    from hw.model.strike import matra_slip
    assert "कीताब" in {matra_slip("किताब", np.random.default_rng(s)) for s in range(30)}
    assert matra_slip("घर", np.random.default_rng(0)) in {"घरं", None}
    assert matra_slip("", np.random.default_rng(0)) is None


def test_hindi_drafts_fall_back(monkeypatch):
    import hw.model.strike as st
    monkeypatch.setattr(st, "SLIP_SHARE", 1.0)
    monkeypatch.setattr(st, "matra_slip", lambda w, rng: None)
    d = Drafts.train(HINDI, "devanagari")
    for seed in range(30):
        out = d.draft(["मैं"], ["घर"], 1, np.random.default_rng(seed))
        assert out and out != ["घर"] and all("ऀ" <= w[0] <= "ॿ" for w in out)


def test_hindi_drafts_use_slips():
    d = Drafts.train(HINDI, "devanagari")
    outs = {tuple(d.draft(["मैं"], ["किताब"], 1, np.random.default_rng(s))) for s in range(60)}
    assert ("कीताब",) in outs


def test_hindi_z_counts_aksharas():
    from hw.model.strike import pick_shape
    assert "z" in {pick_shape(style(0.0), np.random.default_rng(s), "विद्यार्थियों") for s in range(200)}
    assert "z" not in {pick_shape(style(0.0), np.random.default_rng(s), "प्रतिनिधित्वकारी") for s in range(200)}


def test_hindi_page_gets_min_strikes():
    from hw.model.strike import MIN_PER_PAGE
    out = plan_edits(["घर", "किताब"] * 20, style(0.0), Drafts.train(HINDI, "devanagari"),
                     np.random.default_rng(0), on=True)
    assert sum(isinstance(t, tuple) for t in out) >= MIN_PER_PAGE


def test_hindi_start_kind_cuts_whole_aksharas():
    d = Drafts.train(HINDI, "devanagari")
    for seed in range(40):
        out = plan_edits(["किताब"] * 30, style(1.0), d, np.random.default_rng(seed), on=True)
        for t in out:
            if isinstance(t, tuple) and t[0] == "start":
                assert not ("ा" <= t[1][0][-1] <= "्" and len(t[1][0]) == 1)  # never a lone matra
                assert t[1][0][-1] != "्"  # never ends on a virama
