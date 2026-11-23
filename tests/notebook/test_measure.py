from hw.notebook.measure import baseline_row, core_band, slant, thickness, x_height
from tests.notebook import synth

PITCH = 60


def test_x_height():
    ink, _ = synth.word(core=24, asc=16)  # core 24 px, ascender to 40 px
    assert abs(x_height(ink, PITCH) - 0.4) < 0.04


def test_x_height_with_a_joining_stroke():
    # A cursive join puts most ink on the baseline row; the band must still reach the letter tops.
    ink, base = synth.word(n_letters=5, core=24, joiner=True, letter_gap=16)
    assert abs(x_height(ink, PITCH) - 0.4) < 0.04
    assert abs(baseline_row(ink) - base) <= 2


def test_thickness():
    ink, _ = synth.word(thick=4)
    assert abs(thickness(ink, PITCH) * PITCH - 4) < 1


def test_slant():
    assert abs(slant(synth.word(slant=15)[0]) - 15) < 2
    assert abs(slant(synth.word()[0])) < 2


def test_small_slant_is_not_rounded_to_zero():
    # Short strokes are exact to about 1.5 degrees; the old code gave 4 degrees for 2.
    for a in (-5, 2, 3, 6):
        assert abs(slant(synth.word(n_letters=5, slant=a)[0]) - a) < 2


def test_baseline_row():
    ink, base = synth.word(desc=15)
    assert abs(baseline_row(ink) - base) <= 2
    top, bottom = core_band(ink)
    assert top < baseline_row(ink) <= bottom
