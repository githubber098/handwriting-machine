from hw.notebook.measure import baseline_row, core_band, slant, thickness, x_height
from tests.notebook import synth

PITCH = 60


def test_x_height():
    ink, _ = synth.word(core=24, asc=16)  # core 24 px, ascender to 40 px
    assert abs(x_height(ink, PITCH) - 0.4) < 0.04


def test_thickness():
    ink, _ = synth.word(thick=4)
    assert abs(thickness(ink, PITCH) * PITCH - 4) < 1


def test_slant():
    assert abs(slant(synth.word(slant=15)[0]) - 15) < 2
    assert abs(slant(synth.word()[0])) < 2


def test_baseline_row():
    ink, base = synth.word(desc=15)
    assert abs(baseline_row(ink) - base) <= 2
    top, bottom = core_band(ink)
    assert top < bottom == baseline_row(ink)
