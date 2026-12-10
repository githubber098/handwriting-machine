import cv2
import numpy as np

from hw.model.ktrace import trace


def ink_of(*lines, size=128, pen=4):
    im = np.zeros((size, size), np.uint8)
    for pts in lines:
        cv2.polylines(im, [np.array(pts, np.int32)], False, 255, pen)
    return im > 0


def test_a_crossing_is_two_strokes_straight_through():
    strokes = trace(ink_of([(20, 20), (108, 108)], [(20, 108), (108, 20)]))
    assert len(strokes) == 2
    for s in strokes:  # each goes corner to corner
        assert np.hypot(*(s[-1] - s[0])) > 100


def test_a_cusp_is_one_stroke():
    strokes = trace(ink_of([(20, 20), (64, 108), (108, 20)]))
    assert len(strokes) == 1
    assert strokes[0][0][0] < strokes[0][-1][0]  # starts at the left end


def test_a_loop_starts_top_left_and_goes_counterclockwise():
    im = np.zeros((128, 128), np.uint8)
    cv2.circle(im, (64, 64), 40, 255, 4)
    (s,) = trace(im > 0)
    assert s[0][0] < 64 and s[0][1] < 64
    x, y = s[:, 0], s[:, 1]
    assert np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) < 0  # counterclockwise on screen (y down)


def test_scan_ink_drops_the_box_and_the_ruled_line():
    from hw.model.ktrace import scan_ink
    page = np.full((120, 400), 255, np.uint8)
    cv2.rectangle(page, (2, 2), (397, 117), 0, 2)  # box frame
    cv2.line(page, (10, 100), (390, 100), 0, 2)  # ruled line
    cv2.circle(page, (100, 60), 25, 0, 5)  # a letter that touches nothing
    cv2.line(page, (200, 30), (200, 100), 0, 5)  # a stem that touches the ruled line
    ink = scan_ink(cv2.imencode(".png", page)[1].tobytes())
    assert ink.shape[1] < 200 and ink.shape[0] < 80  # only the circle and the stem are left
