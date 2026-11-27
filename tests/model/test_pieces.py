import numpy as np
import pytest
import torch

from hw.model.data import VOCAB, Item
from hw.model.net import Synthesis
from hw.model.pieces import MIN_INSTANCES, build_store, cut, fix_late, load_store, save_store, stroke_places
from hw.model.strokes import from_offsets, to_offsets

torch.manual_seed(0)
NET = Synthesis(len(VOCAB) + 1, hidden=8, k=2, m=2)  # untrained: only shapes matter
NORM = [0.0, 0.0, 1.0, 1.0]


def item(text, strokes):
    return Item(text, to_offsets([np.array(s, float) for s in strokes]), "p")


def seg(x0, x1, y=0.0):
    return [[x0, y], [(x0 + x1) / 2, y - 0.1], [x1, y]]


def test_stroke_places_has_one_place_per_stroke():
    it = item("abc", [seg(0, 0.2), seg(0.3, 0.5), seg(0.6, 0.8)])
    places = stroke_places(NET, NORM, it)
    assert len(places) == 3
    assert [p[0] for p in places] == sorted(p[0] for p in places) and places[0][0] == 0


def test_late_stroke_goes_to_the_letter_it_covers():
    # "th": the t stem, the h, then the t-bar drawn last; the attention was already on "h" for the bar.
    it = item("th", [[[0.05, 0], [0.05, -0.5]], seg(0.2, 0.4), [[-0.05, -0.3], [0.15, -0.3]]])
    raw = [(0, 2, 0.0), (2, 5, 1.0), (5, 7, 1.6)]
    assert [p[2] for p in fix_late(it, raw)] == [0.0, 1.0, 0.0]


def test_cut_keeps_recorded_order():
    it = item("abc", [seg(0, 0.2), seg(0.3, 0.5), seg(0.6, 0.8), seg(0.05, 0.15, -0.3)])
    places = [(0, 3, 0.0), (3, 6, 1.0), (6, 9, 2.0), (9, 12, 0.1)]
    off = cut(it, places, 0, 2)
    strokes = from_offsets(off)
    assert len(strokes) == 3 and off[0, 0] == 0 and off[0, 1] == 0
    assert strokes[2][0, 1] - strokes[0][0, 1] == pytest.approx(-0.3)  # the late stroke stays last, in its place
    assert cut(it, places, 5, 7) is None


def _places_by_letter(net, norm, it):
    """Fake attention: stroke k belongs to letter k."""
    ends = np.flatnonzero(it.offsets[:, 2] > 0.5) + 1
    starts = np.concatenate([[0], ends[:-1]])
    return [(int(a), int(b), float(k)) for k, (a, b) in enumerate(zip(starts, ends))]


def test_filter_drops_odd_cuts():
    good = [item("ab", [seg(0, 0.4), seg(0.6, 1.0)]) for _ in range(5)]
    three = item("ab", [seg(0, 0.4), seg(0.6, 1.0), seg(0.5, 0.55, -0.3)])
    wide = item("ab", [seg(0, 0.4), seg(1.6, 2.0)])
    store = build_store(NET, NORM, good + [three, wide], ["ab"], places=_places_by_letter)
    assert len(store["ab"]) == 5


def test_rare_pieces_are_left_out():
    its = [item("ab", [seg(0, 0.4), seg(0.6, 1.0)]) for _ in range(MIN_INSTANCES - 1)]
    assert "ab" not in build_store(NET, NORM, its, ["ab"], places=_places_by_letter)


def test_pieces_are_cut_from_longer_words():
    its = [item("xab", [seg(0, 0.4), seg(0.6, 1.0), seg(1.2, 1.6)]) for _ in range(MIN_INSTANCES)]
    store = build_store(NET, NORM, its, ["ab"], places=_places_by_letter)
    assert len(store["ab"]) == MIN_INSTANCES
    assert np.ptp(np.cumsum(store["ab"][0][:, 0])) == pytest.approx(1.0)  # "a" and "b" only


def test_case_matters():
    its = [item("The", [seg(0, 0.4), seg(0.6, 1.0), seg(1.2, 1.6)]) for _ in range(MIN_INSTANCES)]
    assert "th" not in build_store(NET, NORM, its, ["th"], places=_places_by_letter)


def test_store_round_trip(tmp_path):
    store = {"th": [to_offsets([np.array(seg(0, 0.4))])] * 3}
    save_store(store, tmp_path / "p.json", 123.0)
    back, mtime = load_store(tmp_path / "p.json")
    assert mtime == 123.0 and np.allclose(back["th"][0], store["th"][0])
