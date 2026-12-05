import cv2
import numpy as np

from hw.model.iiit import ink_of, word_item


def _scan() -> bytes:
    img = np.full((120, 300), 235, np.uint8)
    cv2.line(img, (40, 40), (260, 40), 60, 4)    # headline
    cv2.line(img, (100, 40), (100, 100), 60, 4)  # stem
    cv2.line(img, (0, 115), (299, 115), 90, 3)   # page edge along the bottom border
    return cv2.imencode(".png", img)[1].tobytes()


def test_ink_drops_the_page_edge():
    ink = ink_of(_scan())
    assert ink.shape[0] < 75 and ink.any()  # cut to the headline and stem, not down to the edge line


def test_a_scan_is_traced_at_the_owner_scale():
    text, off, key = word_item(("क", _scan(), "iiit/t/0"), height=0.25, step=0.042)
    assert (text, key) == ("क", "iiit/t/0") and off[-1, 2] == 1
