"""Pen strokes to offset sequences and back (spec 6.1 A). Stroke order never changes (spec 1)."""
import numpy as np

MIN_STEP = 0.03  # pitch units: a point closer than this to the last kept point adds nothing


def simplify(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Drop points closer than MIN_STEP to the last kept point. The first and last point of each
    stroke stay, and a stroke of equal points (a dot) becomes one point."""
    out = []
    for s in strokes:
        keep = [s[0]]
        for p in s[1:]:
            if np.hypot(*(p - keep[-1])) >= MIN_STEP:
                keep.append(p)
        if np.any(s[-1] != keep[-1]):
            keep.append(s[-1])
        out.append(np.array(keep, float))
    return out


def to_offsets(strokes: list[np.ndarray]) -> np.ndarray:
    """(N, 3) float32 [dx, dy, end]. Row 0 is [0, 0, end]; end = 1 on the last point of a stroke."""
    pts = np.concatenate(strokes)
    end = np.zeros(len(pts), np.float32)
    end[np.cumsum([len(s) for s in strokes]) - 1] = 1
    d = np.diff(pts, axis=0, prepend=pts[:1])
    return np.column_stack([d, end]).astype(np.float32)


def from_offsets(off: np.ndarray) -> list[np.ndarray]:
    pts = np.cumsum(off[:, :2].astype(float), axis=0)
    ends = np.flatnonzero(off[:, 2] > 0.5) + 1
    return [s for s in np.split(pts, ends) if len(s)]
