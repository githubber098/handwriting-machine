"""Measurements of one word box (spec 4.2). Each takes the bool ink crop of the box.

Lengths are in ruled-line pitch units, so scan resolution does not change them.
"""
import cv2
import numpy as np


def core_band(word: np.ndarray) -> tuple[int, int]:
    """Top and bottom rows of the x-height band.

    The band holds the rows around the row that crosses the most strokes, with at least half as
    many. Ascenders and descenders cross fewer strokes, so they fall outside. Strokes are counted,
    not pixels, because a cursive join along the baseline has much ink but is one stroke.
    """
    w = word.astype(np.int8)
    rows = (np.diff(w, axis=1) == 1).sum(axis=1) + w[:, 0]  # stroke starts in each row
    peak = int(np.argmax(rows))
    limit = rows[peak] / 2
    top = bottom = peak
    while top > 0 and rows[top - 1] >= limit:
        top -= 1
    while bottom < len(rows) - 1 and rows[bottom + 1] >= limit:
        bottom += 1
    # A join along the baseline is one stroke but much ink: it is still part of the band.
    ink = word.sum(axis=1)
    dense = ink[top:bottom + 1].max() / 2
    while bottom < len(rows) - 1 and ink[bottom + 1] >= dense:
        bottom += 1
    return top, bottom


def x_height(word: np.ndarray, pitch: float) -> float:
    """From stroke center to stroke center, as a pen path draws it. The band holds the ink edges."""
    top, bottom = core_band(word)
    return (bottom - top - thickness(word, 1.0)) / pitch


def baseline_row(word: np.ndarray) -> int:
    """The row of the stroke center at the bottom of the band."""
    return core_band(word)[1] - int(round(thickness(word, 1.0) / 2))


def thickness(word: np.ndarray, pitch: float) -> float:
    """Mean stroke width: for a thin stroke, area / (perimeter / 2) is its width."""
    contours, _ = cv2.findContours(word.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return 2 * float(word.sum()) / perimeter / pitch if perimeter else 0.0


def slant(word: np.ndarray) -> float:
    """Degrees, positive leans right: the shear that makes the strokes most vertical.

    Pixels go into quarter-pixel columns that are then smoothed by the same kernel at every angle.
    Whole-pixel columns would score best at 0 degrees, where no pixel falls between two columns.
    """
    ys, xs = np.nonzero(word)
    if not len(xs):
        return 0.0
    height = word.shape[0] - ys  # rows above the bottom edge
    kernel = np.ones(4)  # 1 px wide
    best, best_score = 0.0, -1.0
    for a in np.arange(-30, 30.25, 0.5):
        c = xs - height * np.tan(np.radians(a))
        cols = np.convolve(np.bincount(np.floor((c - c.min()) * 4).astype(int)), kernel)
        score = float((cols ** 2).sum())
        if score > best_score:
            best, best_score = float(a), score
    return best
