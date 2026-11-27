import json

import numpy as np
import pytest
import torch

from hw.model.data import VOCAB, VocabError
from hw.model.net import Synthesis
from hw.model.render import Style
from hw.model.write import MAX_POINTS_PER_CHAR, SHEET_WORDS, draw, generate, sheet_words

NORM = [0.0, 0.0, 1.0, 1.0]
torch.manual_seed(0)
NET = Synthesis(len(VOCAB) + 1, hidden=8, k=2, m=2)  # untrained
STYLE = Style(thickness=np.array([0.06, 0.08]), gap=np.array([0.5, 0.9]), baseline_offset=np.array([-0.1, 0.0]),
              ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0)


def test_generation_always_ends():
    off = generate(NET, NORM, "hello", seed=0)
    assert 1 <= len(off) <= MAX_POINTS_PER_CHAR * 5
    assert off.shape[1] == 3 and off[-1, 2] == 1  # the last point ends a stroke


def test_same_seed_same_path():
    assert np.array_equal(generate(NET, NORM, "ab", seed=3), generate(NET, NORM, "ab", seed=3))


def test_unknown_char_stops_before_generation():
    with pytest.raises(VocabError, match="₹"):
        generate(NET, NORM, "₹5")


def test_draw_puts_ink_where_the_path_is():
    img = draw([np.array([[0, 0], [1, 0]], float)], pitch_px=50, thick_px=4)
    blue = (img[:, :, 0] > 120) & (img[:, :, 2] < 80)
    assert 45 <= blue.any(axis=0).sum() <= 60


def test_draw_keeps_dots():
    img = draw([np.array([[0, 0], [1, 0]], float), np.array([[0.5, -0.5]], float)], pitch_px=50)
    blue = (img[:, :, 0] > 120) & (img[:, :, 2] < 80)
    rows = np.flatnonzero(blue.any(axis=1))
    assert rows.max() - rows.min() > 20  # the dot is drawn 25 px above the line


def test_sheet_words_are_not_owner_prompts(tmp_path):
    s = {"prompt_id": "w", "text": f"x {SHEET_WORDS[0]}", "script": "roman", "kind": "sentence",
         "strokes": [[{"x": 1, "y": 1, "t": 0}]], "line_pitch": 60, "lines_y": [60]}
    (tmp_path / "hw-session-a.json").write_text(json.dumps({"version": 1, "session_id": "a", "samples": [s]}))
    words = sheet_words(tmp_path)
    assert len(words) == 20 and SHEET_WORDS[0] not in words


def test_default_pen_is_0_5_mm_on_a_7_5_mm_line_gap():
    from hw.model.write import GAP_MM, PEN_MM
    assert PEN_MM == 0.5
    img = draw([np.array([[0, 0], [2, 0]], float)], pitch_px=156)  # one straight stroke
    width_px = ((img[:, img.shape[1] // 2, 2] < 100)).sum()  # ink rows across the middle of the stroke
    assert width_px / 156 * GAP_MM == pytest.approx(PEN_MM, rel=0.1)



def test_line_gaps_vary_but_repeat_with_the_seed():
    from hw.model.write import write_line
    words = write_line(NET, NORM, "ab cd ef gh ij", 1.0, 0, STYLE)
    gaps = [np.concatenate(r.strokes)[:, 0].min() - np.concatenate(l.strokes)[:, 0].max() for l, r in zip(words, words[1:])]
    assert len(words) == 5 and len(set(np.round(gaps, 4))) > 1
    again = write_line(NET, NORM, "ab cd ef gh ij", 1.0, 0, STYLE)
    assert all(np.array_equal(a, b) for w, v in zip(words, again) for a, b in zip(w.strokes, v.strokes))


def test_stray_dots_are_removed_but_real_dots_stay():
    from hw.model.write import drop_stray_dots
    line, dot = np.array([[0, 0], [0.5, 0]], float), np.array([[0.3, -0.3]], float)
    assert len(drop_stray_dots([line, dot], "an")) == 1
    assert len(drop_stray_dots([line, dot], "in")) == 2
    assert len(drop_stray_dots([line, dot, dot + 0.5, dot + 1], "hi.")) == 3  # i-dot and full stop
    assert len(drop_stray_dots([line, np.array([[0, 0], [0, 0.05]])], "an")) == 2  # a short i-stem stays
    assert len(drop_stray_dots([dot], "-")) == 1  # a short hyphen is never removed to nothing


def test_line_keeps_vocab_check():
    from hw.model.write import write_line
    with pytest.raises(VocabError, match="₹"):
        write_line(NET, NORM, "pay ₹5", 1.0, 0, STYLE)


def test_trailing_marks_after_the_last_letter_are_removed():
    from hw.model.write import drop_stray_dots
    s_ = np.array([[0, 0], [0.2, -0.15]], float)  # a letter
    stem, mark = np.array([[-0.2, 0], [-0.2, -0.05]], float), np.array([[0.3, -0.05], [0.33, -0.05]], float)
    assert len(drop_stray_dots([stem, s_, mark], "is")) == 2  # the mark after "s" goes
    i_stem, i_dot = np.array([[0.3, 0], [0.3, -0.05]], float), np.array([[0.3, -0.12], [0.32, -0.12]], float)
    assert len(drop_stray_dots([s_, i_stem, i_dot], "hi")) == 3  # a final "i" keeps its stem and dot
    assert len(drop_stray_dots([s_, mark, mark + [0.1, 0]], "we.")) == 2  # one full stop, one stray


def test_each_word_is_generated_with_a_trailing_space(monkeypatch):
    import hw.model.write as w
    seen = []
    real = w.generate
    monkeypatch.setattr(w, "generate", lambda net, norm, text, *a: seen.append(text) or real(net, norm, text, *a))
    w.write_line(NET, NORM, "to go", 1.0, 0, STYLE)
    assert seen == ["to ", "go "]  # the stop point falls after the space, so the last letter is finished


def test_write_word_finishes_the_last_letter_and_drops_stray_dots(monkeypatch):
    import hw.model.write as w
    seen = []
    real = w.generate
    monkeypatch.setattr(w, "generate", lambda net, norm, text, *a: seen.append(text) or real(net, norm, text, *a))
    strokes, hit_limit = w.write_word(NET, NORM, "go", 1.0, 0)
    assert seen == ["go "] and strokes and isinstance(hit_limit, bool)


def test_final_j_and_hyphen_keep_their_marks():
    from hw.model.write import drop_stray_dots
    letter = np.array([[0, 0], [0.2, -0.15]], float)
    mark = np.array([[0.3, -0.05], [0.33, -0.05]], float)
    assert len(drop_stray_dots([letter, mark], "Raj")) == 2
    assert len(drop_stray_dots([letter, mark], "a-")) == 2


def test_a_started_next_word_after_the_space_is_removed():
    from hw.model.write import drop_next_word
    a = np.array([[-0.12, 0], [0.13, 0.1]], float)
    dot = np.array([[0.0, -0.2]], float)
    start = np.array([[1.77, -0.1], [1.93, -0.03]], float)  # run 9: the model began a new word after "a "
    assert [len(s) for s in drop_next_word([a, dot, start, dot])] == [2, 1]
    near = np.array([[0.3, 0], [0.5, 0.1]], float)  # a letter after a short pen lift stays
    assert len(drop_next_word([a, near])) == 2


def test_marks_before_the_first_letter_are_removed():
    # The owner found a stray dot before "came" (2026-11-26); a first "i" or a quote keeps its marks.
    from hw.model.write import drop_stray_dots
    c_ = np.array([[0, 0], [0.2, -0.15]], float)  # a letter
    mark = np.array([[-0.3, -0.05], [-0.27, -0.05]], float)
    assert len(drop_stray_dots([mark, c_], "came")) == 1
    i_stem, i_dot = np.array([[-0.2, 0], [-0.2, -0.05]], float), np.array([[-0.2, -0.12], [-0.18, -0.12]], float)
    assert len(drop_stray_dots([i_stem, i_dot, c_], "in")) == 3
    assert len(drop_stray_dots([mark, c_], "'cause")) == 2


def test_no_pieces_is_plan_5_output():
    # Recorded from plan 5 generate (2026-11-27): without pieces, the same seed gives the same path.
    for s, (n, total) in enumerate([(47, 56.8398), (46, 57.2247), (47, 66.5657)]):
        off = generate(NET, NORM, "ab ", 1.0, s, pieces=())
        assert len(off) == n and round(float(np.abs(off).sum()), 4) == total


def _piece():
    from hw.model.strokes import to_offsets
    return to_offsets([np.array([[0, 0], [0.1, -0.2], [0.2, 0]]), np.array([[0.3, -0.1], [0.4, -0.1]])])


def test_piece_rows_are_in_the_output(monkeypatch):
    def past_piece(o):  # an untrained net does not move its attention; here it is on "b"
        phi = torch.zeros_like(o.phi)
        phi[..., 1] = 1.0
        return phi
    _patched(monkeypatch, phi=past_piece)
    piece = _piece()
    off = generate(NET, NORM, "ab ", 1.0, 0, pieces=[(0, 2, piece)])
    assert np.allclose(off[1:len(piece)], piece[1:])  # row 0 is the join, chosen by model A


def _patched(monkeypatch, **fields):
    import dataclasses
    real = NET.step

    def step(*a, **k):
        o, state = real(*a, **k)
        return dataclasses.replace(o, **{name: f(o) for name, f in fields.items()}), state
    monkeypatch.setattr(NET, "step", step)


def test_no_pen_lift_falls_back(monkeypatch):
    import hw.model.write as w
    _patched(monkeypatch, e_hat=lambda o: torch.full_like(o.e_hat, -50.0))
    with pytest.raises(w.PieceError):
        generate(NET, NORM, "ab ", 1.0, 0, pieces=[(1, 2, _piece())])
    before = w.FALLBACKS[0]
    store = {"b": [_piece()] * 3, "ab": [_piece()] * 3}
    strokes, _ = w.write_word(NET, NORM, "xab", 1.0, 0, store=store, rng=np.random.default_rng(0))
    assert strokes and w.FALLBACKS[0] == before + 1


def test_attention_reads_past_the_piece(monkeypatch):
    # After a piece, model A reads the next letter, so it does not write the piece's last letter again.
    seen = []
    real = NET.step

    def step(x, state, *a, **k):
        seen.append(None if state is None else state[1].clone())
        return real(x, state, *a, **k)
    monkeypatch.setattr(NET, "step", step)
    piece = _piece()
    generate(NET, NORM, "abc ", 1.0, 0, pieces=[(0, 2, piece)])
    after = seen[1 + len(piece)]  # first step, the piece rows, then model A again
    assert after is not None and float(after.min()) >= 3.0  # place 3 is "c"
