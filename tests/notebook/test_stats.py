import json

import cv2
import pytest

from hw.notebook.labels import import_pages, load_label
from hw.notebook.stats import page_stats, script_stats
from tests.notebook import synth

PITCH = 60


def _line_of_words(n=4, gap=30, off=0):
    """n words on ruled line 2, with `gap` px between the ink of neighbors."""
    ink, base = synth.word()
    cols = ink.any(axis=0).nonzero()[0]
    step = cols[-1] - cols[0] + 1 + gap
    return [(2, 100 + i * step, ink, base, off) for i in range(n)]


def _imported(tmp_path, name="x", script="roman", **kw):
    inbox = tmp_path / f"inbox-{name}"
    inbox.mkdir()
    cv2.imwrite(str(inbox / f"{name}.png"), synth.page(pitch=PITCH, **kw))
    out = tmp_path / "nb"
    import_pages(inbox, out, script)
    return out, cv2.imread(str(out / "pages" / f"{name}.png")), load_label(out / "labels" / f"{name}.json")


def test_gaps_in_pitch_units(tmp_path):
    _, page, label = _imported(tmp_path, words=_line_of_words(gap=30))
    assert page_stats(page, label)["gap"] == pytest.approx([0.5, 0.5, 0.5], abs=0.05)


def test_word_above_line_has_negative_offset(tmp_path):
    _, page, label = _imported(tmp_path, words=_line_of_words(n=1, off=-12))
    assert page_stats(page, label)["baseline_offset"] == pytest.approx([-0.2], abs=0.05)


def test_struck_words_count_for_rate_only(tmp_path):
    out, _, label = _imported(tmp_path, words=_line_of_words())
    label["words"][1]["strike"] = "double"
    label["checked"] = True
    (out / "labels" / "x.json").write_text(json.dumps(label))
    s = script_stats(out / "labels", out / "pages")["roman"]
    assert s["strike_rate"] == 0.25 and s["strike_shapes"]["double"] == 1
    assert len(s["x_height"]) == 3 and s["words"] == 4 and s["pages"] == 1


def test_stats_skip_unchecked_pages(tmp_path):
    out, _, label = _imported(tmp_path, "r", words=_line_of_words())
    _imported(tmp_path, "k", script="kannada", words=_line_of_words())
    label["checked"] = True
    (out / "labels" / "r.json").write_text(json.dumps(label))
    assert set(script_stats(out / "labels", out / "pages")) == {"roman"}
    (tmp_path / "empty").mkdir()
    assert script_stats(tmp_path / "empty", out / "pages") == {}


def test_line_end_counts_only_for_real_wraps(tmp_path):
    # Line 2 ends early (a point ends there): the next line's first word would have fit, so it is left out.
    # Line 3 is full: the next line's first word would not fit, so its end space is a real wrap.
    ink, base = synth.word()
    wide, wbase = synth.word(n_letters=12)
    words = [(2, 100, ink, base, 0),                              # short line: a point that ends early
             (3, 100, wide, wbase, 0), (3, 400, wide, wbase, 0),  # a full line
             (4, 100, wide, wbase, 0)]                            # first word of line 4 is wide
    _, page, label = _imported(tmp_path, words=words)
    s = page_stats(page, label)
    assert len(s["right_end"]) == 1  # only line 3; line 2 ended early and line 4 has no next line
    assert s["right_end"][0] < (wide.shape[1] + 30) / PITCH


def test_left_margin_only_from_a_margin_line(tmp_path):
    # x0 near the page edge means no margin line was found: the edge says nothing about the writer.
    _, page, label = _imported(tmp_path, words=_line_of_words())
    assert page_stats(page, {**label, "x0": 10})["left_margin"] == []
    assert page_stats(page, {**label, "x0": 70})["left_margin"] == pytest.approx([0.5], abs=0.1)
