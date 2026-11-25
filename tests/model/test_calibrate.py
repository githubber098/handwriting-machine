import numpy as np
import pytest

from hw.model.calibrate import calibrate, measure_word, shear

N = [np.array([[0, 0], [0, -0.13], [0.1, -0.13], [0.1, 0]], float)]  # an "n" with x-height 0.13


def test_shear_leans_right():
    [bar] = shear([np.array([[0, 0], [0, -1]], float)], 10)
    assert bar[1, 0] == pytest.approx(np.tan(np.radians(10))) and bar[0, 0] == 0


def test_measure_word_reads_slant_and_height():
    h, s = measure_word(shear(N, 8))
    assert h == pytest.approx(0.13, abs=0.02) and s == pytest.approx(8, abs=2)


def test_calibration_matches_medians():
    c = calibrate([(0.10, 2.0)] * 10, {"x_height": [0.13] * 5, "slant": [-0.5] * 5})
    assert c["x_scale"] == pytest.approx(1.3) and c["shear_deg"] == pytest.approx(-2.5)


def test_calibration_is_clamped():
    c = calibrate([(0.01, 40.0)] * 10, {"x_height": [0.13], "slant": [0.0]})
    assert c["x_scale"] == 2.0 and c["shear_deg"] == -20.0


def test_unreadable_words_are_skipped():
    c = calibrate([(0.10, 0.0)] * 10 + [(0.0, 5.0), (float("nan"), 5.0)], {"x_height": [0.13], "slant": [0.0]})
    assert c["x_scale"] == pytest.approx(1.3) and c["shear_deg"] == 0.0
    with pytest.raises(ValueError, match="fewer than 10"):
        calibrate([(0.10, 0.0)] * 9 + [(0.0, 0.0)], {"x_height": [0.13], "slant": [0.0]})


P = [np.array([[0.2, 0], [0.2, -0.13], [0.3, -0.13], [0.3, 0], [0.2, 0]], float),
     np.array([[0.2, y] for y in np.linspace(0, 0.35, 30)], float)]  # a "p": its long tail has many points


def test_baseline_is_the_notebook_baseline_not_the_tail():
    from hw.model.calibrate import word_baseline
    assert word_baseline(N + P) == pytest.approx(0.0, abs=0.015)
    assert word_baseline([s + [0, 0.2] for s in N + P]) == pytest.approx(0.2, abs=0.015)
