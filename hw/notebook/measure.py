"""Measurements of one word box (spec 4.2). Each takes the bool ink crop of the box.

Lengths are in ruled-line pitch units, so scan resolution does not change them.
"""
import cv2
import numpy as np


def core_band(word: np.ndarray) -> tuple[int, int]:
    """Top and bottom rows of the x-height band.

    The band holds the rows around the densest row with at least half of its ink.
    Ascenders and descenders have fewer strokes, so they fall outside.
    """
    rows = word.sum(axis=1)
    peak = int(np.argmax(rows))
    limit = rows[peak] / 2
    top = bottom = peak
    while top > 0 and rows[top - 1] >= limit:
        top -= 1
    while bottom < len(rows) - 1 and rows[bottom + 1] >= limit:
        bottom += 1
    return top, bottom


def x_height(word: np.ndarray, pitch: float) -> float:
    top, bottom = core_band(word)
    return (bottom - top) / pitch


def baseline_row(word: np.ndarray) -> int:
    return core_band(word)[1]


def thickness(word: np.ndarray, pitch: float) -> float:
    """Mean stroke width: for a thin stroke, area / (perimeter / 2) is its width."""
    contours, _ = cv2.findContours(word.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return 2 * float(word.sum()) / perimeter / pitch if perimeter else 0.0


def slant(word: np.ndarray) -> float:
    """Degrees, positive leans right: the shear that makes the strokes most vertical.

    Each pixel is spread over its two nearest columns, so pixel rounding does not decide the angle.
    """
    ys, xs = np.nonzero(word)
    if not len(xs):
        return 0.0
    height = word.shape[0] - ys  # rows above the bottom edge
    best, best_score = 0.0, -1.0
    for a in np.arange(-45, 45.25, 0.5):
        c = xs - height * np.tan(np.radians(a))
        c = c - c.min()
        i = np.floor(c).astype(int)
        f = c - i
        n = i.max() + 2
        cols = np.bincount(i, 1 - f, minlength=n) + np.bincount(i + 1, f, minlength=n)
        score = float((cols ** 2).sum())
        if score > best_score:
            best, best_score = float(a), score
    return best
