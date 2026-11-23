"""Pages closer to real scans (final review C1-C3, I2, I3, I5)."""
import pytest

from hw.notebook.ink import ink_mask, propose_words
from hw.notebook.page import find_ruled_lines
from tests.notebook import synth

CASES = {
    "blue ballpoint": dict(ink=(140, 60, 30)),
    "light blue gel ink": dict(ink=(200, 120, 60)),
    "dark navy ink": dict(ink=(70, 35, 25)),
    "black ruled lines": dict(line_color=(40, 40, 40)),
    "grey lines with photo noise": dict(line_color=(190, 190, 190), noise=4),
    "faint lines in warm light": dict(line_color=(205, 200, 195), noise=3),
    "broken faint lines": dict(dotted=True),
}


@pytest.mark.parametrize("case", CASES)
def test_real_page_kinds(case):
    img, truth = synth.realistic(**CASES[case])
    r = find_ruled_lines(img, case)
    assert len(r.ys) == 8
    m = ink_mask(img, r)
    assert (m & truth).sum() / truth.sum() > 0.9  # the ink stays
    assert len(propose_words(m, r)) == 24


@pytest.mark.parametrize("lean", [0.0, 2.0, -2.0])
def test_red_margin_line_is_not_a_word_and_sets_the_margin(lean):
    img, _ = synth.realistic(margin=True, lean=lean)
    r = find_ruled_lines(img, "margin")
    boxes = propose_words(ink_mask(img, r), r)
    assert len(boxes) == 24 and max(b.h for b in boxes) < 1.5 * r.pitch
    assert abs(r.x0 - 80) <= 3


def test_black_is_never_ink():
    img, _ = synth.realistic(ink=(30, 30, 30), line_color=(40, 40, 40))
    r = find_ruled_lines(img, "black")
    assert ink_mask(img, r).sum() == 0 and propose_words(ink_mask(img, r), r) == []
