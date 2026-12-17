import json

import numpy as np
import pytest
import torch

from hw.model.data import VOCAB
from hw.model.net import Synthesis
from hw.model.calibrate import word_baseline
from hw.model.render import Style, StyleError, Word, load_style, render
from hw.model.write import write_line
from hw.notebook.measure import thickness

NORM = [0.0, 0.0, 1.0, 1.0]
torch.manual_seed(0)
NET = Synthesis(len(VOCAB) + 1, hidden=8, k=2, m=2)  # untrained
STYLE = Style(thickness=np.array([0.07]), gap=np.array([0.8]), baseline_offset=np.array([-0.09]),
              ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0)


PAGE = {"left_margin": [0.2], "right_end": [0.8], "drift_slope": [0.0], "strike_rate": 0.014,
        "strike_shapes": {"single": 8, "double": 3, "scribble": 5}}


def _stats(tmp_path):
    f = tmp_path / "stats.json"
    f.write_text(json.dumps({"roman": {"thickness": [0.07], "gap": [0.8], "baseline_offset": [-0.09],
                                       "ink_bgr": [95, 67, 64], "ink_sd": 8.0} | PAGE}))
    return f


def test_missing_stats_names_the_command(tmp_path):
    with pytest.raises(StyleError, match="notebook stats"):
        load_style(tmp_path / "none.json", tmp_path / "cal.json")
    (tmp_path / "k.json").write_text(json.dumps({"kannada": {}}))
    with pytest.raises(StyleError, match="notebook stats"):
        load_style(tmp_path / "k.json", tmp_path / "cal.json")


def test_values_one_page_could_not_measure_come_from_english(tmp_path):
    f = _stats(tmp_path)
    d = json.loads(f.read_text())
    d["kannada"] = d["roman"] | {"gap": [0.5], "left_margin": [], "right_end": []}
    f.write_text(json.dumps(d))
    s = load_style(f, tmp_path / "none.json", "kannada")
    assert s.right_end.tolist() == [0.8] and s.left_margin.tolist() == [0.2] and s.gap.tolist() == [0.5]


def test_no_calibration_means_no_change(tmp_path):
    s = load_style(_stats(tmp_path), tmp_path / "none.json")
    assert s.x_scale == 1.0 and s.shear_deg == 0.0 and s.ink_bgr == (95, 67, 64)
    (tmp_path / "cal.json").write_text(json.dumps({"x_scale": 1.2, "shear_deg": -3.0}))
    s = load_style(_stats(tmp_path), tmp_path / "cal.json")
    assert s.x_scale == 1.2 and s.shear_deg == -3.0


def test_gaps_and_offsets_come_from_the_notebook():
    words = write_line(NET, NORM, "ab cd ef gh", 1.0, 0, STYLE)
    for l, r in zip(words, words[1:]):
        edge = np.concatenate(r.strokes)[:, 0].min() - np.concatenate(l.strokes)[:, 0].max() - (np.mean(l.widths) + np.mean(r.widths)) / 2
        assert edge == pytest.approx(0.8, abs=0.01)
    for w in words:
        assert word_baseline(w.strokes) == pytest.approx(-0.09, abs=0.015)
        assert w.widths == [0.07] * len(w.strokes)


def test_render_width_is_the_word_width():
    img = render([Word([np.array([[0, 0], [2, 0]], float)], [0.07])], STYLE, seed=0)
    ink = (img[:, :, 0].astype(int) - img[:, :, 2]) > 15  # blue ink; the grey ruled line has no color
    assert thickness(ink, 156) == pytest.approx(0.07, rel=0.1)


def test_render_uses_the_ink_color():
    img = render([Word([np.array([[0, 0], [2, 0]], float)], [0.07])], STYLE, seed=0)
    core = img[(img[:, :, 0].astype(int) - img[:, :, 2]) > 25]
    assert np.median(core, axis=0) == pytest.approx([95, 67, 64], abs=5)


def test_same_seed_same_image():
    a = render(write_line(NET, NORM, "ab cd", 1.0, 3, STYLE), STYLE, 3)
    b = render(write_line(NET, NORM, "ab cd", 1.0, 3, STYLE), STYLE, 3)
    assert np.array_equal(a, b)


def test_style_drops_extreme_notebook_values(tmp_path):
    # Wrong word boxes give gaps of -3 or 16 line gaps and offsets of a whole line; those words float away.
    f = tmp_path / "stats.json"
    mid = list(np.linspace(0.5, 1.0, 98))
    f.write_text(json.dumps({"roman": {"thickness": [0.02] + [0.07] * 98 + [0.12], "gap": [-3.0] + mid + [16.0],
                                       "baseline_offset": [-3.5] + [-0.09] * 98 + [3.5],
                                       "ink_bgr": [95, 67, 64], "ink_sd": 8.0} | PAGE}))
    s = load_style(f, tmp_path / "none.json")
    assert s.gap.min() >= 0.5 and s.gap.max() <= 1.0 and len(set(s.thickness)) == 1
    assert set(s.baseline_offset) == {-0.09}


def test_pen_and_gaps_are_the_owners_choice(tmp_path):
    # The owner compared options with a notebook line: a 0.385 mm pen on a 7.5 mm gap, then 0.3 mm. Gaps were 60% of the
    # notebook gaps until 2026-11-27; the blind test showed the made lines too packed, so the owner chose full gaps.
    s = load_style(_stats(tmp_path), tmp_path / "none.json")
    assert np.median(s.thickness) == pytest.approx(0.3 / 7.5)
    assert s.gap == pytest.approx([0.8])


def test_descender_words_sit_on_their_baseline(monkeypatch):
    import hw.model.write as w
    from hw.model.calibrate import word_baseline
    from tests.model.test_calibrate import N, P
    monkeypatch.setattr(w, "write_word", lambda *a, **k: ([s.copy() for s in N + P], False))
    [word] = w.write_line(NET, NORM, "np", 1.0, 0, STYLE)
    assert word_baseline(word.strokes) == pytest.approx(-0.09, abs=0.015)


def test_pen_width_changes_from_stroke_to_stroke():
    # One width per word made whole words lighter or heavier, which looks generated (owner, 2026-11-26).
    style = Style(thickness=np.array([0.05, 0.06, 0.07]), gap=np.array([0.5]), baseline_offset=np.array([0.0]),
                  ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0)
    words = write_line(NET, NORM, "abcdef ghijkl", 1.0, 0, style)
    assert all(len(w.widths) == len(w.strokes) for w in words)
    assert any(len(set(w.widths)) > 1 for w in words if len(w.strokes) > 1)


def test_style_has_page_stats(tmp_path):
    f = tmp_path / "stats.json"
    margins = [-1.5] + list(np.linspace(-0.5, 0.6, 98)) + [0.8]
    f.write_text(json.dumps({"roman": {"thickness": [0.07], "gap": [0.8], "baseline_offset": [-0.09],
                                       "ink_bgr": [95, 67, 64], "ink_sd": 8.0} | PAGE | {"left_margin": margins,
                                       "right_end": [0.2, 0.8, 1.9], "drift_slope": [-0.01, 0.0, 0.02]}}))
    s = load_style(f, tmp_path / "none.json")
    # Starts left of the margin line are pointers ("->", "1."), which pages do not write (owner, 2026-11-26).
    # They are left out, not moved to the margin line: moved, a quarter of the lines crossed it.
    assert s.left_margin.min() >= 0 and s.left_margin.max() <= 0.8
    from hw.model.render import _middle
    assert len(s.left_margin) == (_middle(margins) >= 0).sum()
    assert len(s.right_end) and len(s.drift_slope)
    assert s.strike_rate == 0.014 and s.strike_shapes == {"single": 8, "double": 3, "scribble": 5}


def test_missing_page_stats_names_the_command(tmp_path):
    f = tmp_path / "stats.json"
    f.write_text(json.dumps({"roman": {"thickness": [0.07], "gap": [0.8], "baseline_offset": [-0.09],
                                       "ink_bgr": [95, 67, 64], "ink_sd": 8.0}}))
    with pytest.raises(StyleError, match="hw notebook stats"):
        load_style(f, tmp_path / "none.json")


def test_make_word_starts_at_zero(monkeypatch):
    import hw.model.write as w
    from tests.model.test_calibrate import N, P
    monkeypatch.setattr(w, "write_word", lambda *a, **k: ([s.copy() + [3.0, 0.4] for s in N + P], False))
    rng = np.random.default_rng(0)
    a = w.make_word(NET, NORM, "np", 1.0, 0, STYLE, rng)
    pts = np.concatenate(a.strokes)
    assert pts[:, 0].min() == pytest.approx(0, abs=1e-6)
    assert word_baseline(a.strokes) == pytest.approx(0, abs=0.015)
    b = w.make_word(NET, NORM, "np", 1.0, 0, STYLE, np.random.default_rng(0), size=1.05)  # the same slant as a
    width = lambda word: np.ptp(np.concatenate(word.strokes)[:, 0])
    assert width(b) == pytest.approx(1.05 * width(a), rel=1e-6)


def test_page_has_the_notebook_size():
    from hw.model.page import LINE_WIDTH, LINES, MARGIN, TOP
    from hw.model.render import LINE, render_page
    img = render_page([], STYLE, 0, pitch_px=40)
    assert img.shape == ((TOP + LINES + 1) * 40, (MARGIN + LINE_WIDTH) * 40, 3)
    column = img[:, img.shape[1] - 5]
    assert (column == LINE).all(1).sum() == LINES
    row = img[int((TOP + LINES / 2 + 0.5) * 40)]
    assert (row == LINE).all(1).sum() == 1  # the margin line


def test_same_seed_same_page():
    from hw.model.render import render_page
    words = [Word([np.array([[0, 0], [1.0, -0.4], [2.0, 0]]) + [1, 3]], [0.07])]
    assert (render_page(words, STYLE, 3, 40) == render_page(words, STYLE, 3, 40)).all()
    assert (render_page(words, STYLE, 3, 40) < 200).any()


def test_load_style_falls_back_to_roman(tmp_path, capsys):
    stats = _stats(tmp_path)
    s = load_style(stats, tmp_path / "none.json", "devanagari")
    assert s.gap.tolist() == load_style(stats, tmp_path / "none.json").gap.tolist()
    assert "English values" in capsys.readouterr().out


def test_load_style_reads_devanagari(tmp_path):
    f = _stats(tmp_path)
    data = json.loads(f.read_text())
    data["devanagari"] = data["roman"] | {"gap": [1.1]}
    f.write_text(json.dumps(data))
    assert load_style(f, tmp_path / "none.json", "devanagari").gap.tolist() == [1.1]
