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


def test_stats_hold_the_ink_color(tmp_path):
    import numpy as np
    from hw.notebook.ink import ink_mask
    from hw.notebook.page import RuledLines
    out, page, label = _imported(tmp_path, words=_line_of_words())
    ink = ink_mask(page, RuledLines(label["ruled_ys"], label["pitch"], 0.0, label["x0"], label["x1"]))
    rng = np.random.default_rng(0)
    for i, w in enumerate(label["words"]):
        box = np.zeros(ink.shape, bool)
        box[w["y"]:w["y"] + w["h"], w["x"]:w["x"] + w["w"]] = True
        m = box & ink
        color = (200, 120, 20) if i == 3 else (150, 70, 40)  # word 3 is struck out: its color must not count
        page[m] = np.clip(np.array(color) + rng.normal(0, 8, (m.sum(), 1)), 0, 255)
    label["words"][3]["strike"] = "single"
    label["checked"] = True
    import cv2
    cv2.imwrite(str(out / "pages" / "x.png"), page)
    (out / "labels" / "x.json").write_text(json.dumps(label))
    s = script_stats(out / "labels", out / "pages")["roman"]
    assert s["ink_bgr"] == pytest.approx([150, 70, 40], abs=3)
    assert s["ink_sd"] == pytest.approx(8, abs=2)
    assert "ink" not in s  # the raw pixels are not written to stats.json


def test_ink_color_is_measured_against_the_paper(tmp_path):
    # A grey photo (paper at 80%) makes the ink darker too; on white paper it is the same blue.
    import numpy as np
    from hw.notebook.ink import ink_mask
    from hw.notebook.page import RuledLines
    out, page, label = _imported(tmp_path, words=_line_of_words())
    ink = ink_mask(page, RuledLines(label["ruled_ys"], label["pitch"], 0.0, label["x0"], label["x1"]))
    page[ink] = (150, 70, 40)
    page = (page.astype(float) * 0.8).astype(np.uint8)
    label["checked"] = True
    import cv2
    cv2.imwrite(str(out / "pages" / "x.png"), page)
    (out / "labels" / "x.json").write_text(json.dumps(label))
    s = script_stats(out / "labels", out / "pages")["roman"]
    assert s["ink_bgr"] == pytest.approx([150, 70, 40], abs=5)
