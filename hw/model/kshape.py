"""Model K's shape check for its own words, in place of OCR (no OCR reads Kannada; Kannada spec 10).

A written word is drawn, thinned and scaled to the size of the same word in each font, and compared by chamfer
distance (the mean gap in pixels between the two skeletons, both ways); the best font counts.
On the owner's 102 words (2026-12-10): AUC 0.94 against a different word, 0.80 against the word with one akshara
changed. The limit is the owner's 80th percentile: it keeps 79% of right words and drops 60% of one-akshara errors.
"""
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from hw.model.cpar import thin

H = 48  # skeleton height in pixels
KEEP = 80  # percentile of the owner's distances: the limit


@lru_cache(maxsize=20_000)
def _font(word: str, font: str) -> np.ndarray:
    png = subprocess.run(["hb-view", "--font-size=64", "--margin=4", "--output-format=png", "-o", "/dev/stdout", font,
                          word], capture_output=True, check=True).stdout
    return _skeleton(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE) < 128)


def _skeleton(ink: np.ndarray, width: int | None = None) -> np.ndarray:
    ys, xs = np.nonzero(ink)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    width = width or max(1, int(ink.shape[1] * H / ink.shape[0]))
    return thin(cv2.resize(ink * 255, (width, H), interpolation=cv2.INTER_AREA) > 60).astype(bool)


def _pen(strokes: list[np.ndarray]) -> np.ndarray:
    """Ink of the strokes (y down), 200 px high, with a pen about as wide as a font stroke."""
    p0 = np.concatenate(strokes)
    lo, k = p0.min(0), 200 / max(float(np.ptp(p0[:, 1])), 1e-6)
    size = (np.ptp(p0, 0) * k).astype(int) + 9
    im = np.zeros((size[1], size[0]), np.uint8)
    for s in strokes:
        cv2.polylines(im, [((s - lo) * k + 4).astype(np.int32)], False, 1, 6)
    return im > 0


def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
    return float(db[a].mean() + da[b].mean()) / 2


def distance(strokes: list[np.ndarray], word: str, fonts: list[Path]) -> float:
    """Chamfer distance from the strokes (x, y with y down) to the word in its nearest font."""
    pen = _pen(strokes)
    out = float("inf")
    for f in fonts:
        ref = _font(word, str(f))
        sk = _skeleton(pen, ref.shape[1])
        if sk.any() and ref.any():
            out = min(out, _chamfer(sk, ref))
    return out


def limit(own: list[tuple[list[np.ndarray], str]], fonts: list[Path]) -> float:
    """The distance limit: the KEEP percentile of the owner's (strokes, word) distances."""
    return float(np.percentile([distance(s, w, fonts) for s, w in own], KEEP))
