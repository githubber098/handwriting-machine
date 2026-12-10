import shutil
from pathlib import Path

import numpy as np
import pytest

from hw.model import kshape

FONT = Path(__file__).parents[2] / "data/fonts/kannada/NotoSansKannada[wdth,wght].ttf"


@pytest.mark.skipif(not FONT.exists() or not shutil.which("hb-view"), reason="needs the Kannada font and hb-view")
def test_a_word_is_nearer_to_itself_than_to_another_word():
    ys, xs = np.nonzero(kshape._font("ಮನೆ", str(FONT)))
    strokes = [np.array([[x, y], [x + 0.5, y]], float) for x, y in zip(xs, ys)]  # the font's own skeleton as ink
    assert kshape.distance(strokes, "ಮನೆ", [FONT]) < kshape.distance(strokes, "ಹಬ್ಬ", [FONT])
