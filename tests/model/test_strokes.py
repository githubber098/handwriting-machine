import numpy as np

from hw.model.strokes import from_offsets, simplify, to_offsets


def test_duplicates_go_and_order_stays():
    a = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [2, 0]], float)
    b = np.array([[5, 5], [5, 6]], float)  # a later touch-up stroke
    out = simplify([a, b])
    assert [len(s) for s in out] == [3, 2] and out[1][0].tolist() == [5, 5]


def test_dots_survive():
    dot = np.array([[3, 3], [3, 3], [3, 3]], float)
    assert [len(s) for s in simplify([dot])] == [1]


def test_close_points_are_dropped_but_stroke_ends_stay():
    s = np.array([[0, 0], [0.01, 0], [0.02, 0], [0.5, 0], [0.51, 0]], float)
    assert simplify([s])[0].tolist() == [[0, 0], [0.5, 0], [0.51, 0]]


def test_offsets_round_trip():
    strokes = [np.array([[0, 0], [1, 0]], float), np.array([[3, 3]], float)]
    off = to_offsets(strokes)
    assert off.shape == (3, 3) and off.dtype == np.float32
    assert off[:, 2].tolist() == [0, 1, 1] and off[0, :2].tolist() == [0, 0]
    assert [b.tolist() for b in from_offsets(off)] == [[[0, 0], [1, 0]], [[3, 3]]]
