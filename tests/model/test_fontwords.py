import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from hw.model.fontwords import top_words, word_item

FONT = Path("/System/Library/Fonts/Supplemental/DevanagariMT.ttc")


def test_top_words_are_counted_and_writable():
    assert top_words("राम और श्याम और राम abc राम", 2) == ["राम", "और"]


@pytest.mark.skipif(not shutil.which("hb-view") or not FONT.exists(), reason="needs hb-view and a Devanagari font")
def test_a_word_is_traced_at_the_owner_scale():
    text, off, key = word_item(("किताब", str(FONT), 7), height=0.25, step=0.042)
    assert (text, key) == ("किताब", "font/DevanagariMT/7")
    ys = np.cumsum(off[:, 1])
    assert abs((np.percentile(ys, 90) - np.percentile(ys, 10)) - 0.25) < 0.05
    assert off[-1, 2] == 1
