import json

import numpy as np
import pytest
import torch

from hw.model.data import VOCAB, VocabError
from hw.model.net import Synthesis
from hw.model.write import MAX_POINTS_PER_CHAR, SHEET_WORDS, draw, generate, sheet_words

NORM = [0.0, 0.0, 1.0, 1.0]
torch.manual_seed(0)
NET = Synthesis(len(VOCAB) + 1, hidden=8, k=2, m=2)  # untrained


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


def test_default_pen_is_0_6_mm_on_a_7_5_mm_line_gap():
    from hw.model.write import GAP_MM, PEN_MM
    img = draw([np.array([[0, 0], [2, 0]], float)])  # one straight stroke, 2 gaps long
    pitch_px = img.shape[1] / 4  # draw pads one gap on each side
    width_px = ((img[:, img.shape[1] // 2, 2] < 100)).sum()  # ink rows across the middle of the stroke
    assert width_px / pitch_px * GAP_MM == pytest.approx(PEN_MM, rel=0.1)
