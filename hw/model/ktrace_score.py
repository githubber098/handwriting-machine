"""Score the Kannada tracer against real pen paths: render each path as ink, trace it, compare (DTW, pixels).

    uv run python -m hw.model.ktrace_score --chars74k data/chars74k/Kannada/Hnd/Trj --sessions data/sessions

A trace is "good" when its points, in pen order, are on average within 4 px of the real path (ink 128 px high).
2026-12-10: Chars74K 48% good (3 sets of 300 aksharas), owner's words 44%; the Hindi tracer gets 19% on both.
"""
import argparse
import random
import re
from pathlib import Path

import cv2
import numpy as np

from hw.model.cpar import _resample

SIZE, PEN, GOOD = 128, 4, 4.0


def chars74k_strokes(path: Path) -> list[np.ndarray]:
    """(x, y) strokes of one Chars74K .m trajectory file (Matlab cell arrays `rows` and `cols`)."""
    t = path.read_text()

    def part(name):
        body = re.search(name + r" = \{(.*?)\};", t, re.S).group(1)
        return [np.array([float(v) for v in b.split()]) for b in re.findall(r"\[(.*?)\]", body, re.S)]
    return [np.stack([c, r], 1) for r, c in zip(part("rows"), part("cols")) if len(r) > 1]


def render(strokes: list[np.ndarray], word: bool, pen: int = PEN) -> tuple[np.ndarray, list[np.ndarray]]:
    """(ink mask, the strokes in its pixels). A word is SIZE px high; an akshara fits in SIZE x SIZE."""
    allp = np.concatenate(strokes)
    lo, hi = allp.min(0), allp.max(0)
    sc = (SIZE - 16) / max(hi[1] - lo[1] if word else max(hi - lo), 1)
    strokes = [(s - lo) * sc + 8 for s in strokes]
    im = np.zeros((SIZE, int((hi[0] - lo[0]) * sc) + 16), np.uint8)
    for s in strokes:
        cv2.polylines(im, [np.round(s * 4).astype(np.int32)], False, 255, pen, cv2.LINE_AA, shift=2)
    return im > 127, strokes


def _seq(strokes: list[np.ndarray], n: int) -> np.ndarray:
    pts = np.concatenate([_resample(s, 1.0) for s in strokes if len(s)])
    return pts[np.linspace(0, len(pts) - 1, n).round().astype(int)]


def dtw(a: list[np.ndarray], b: list[np.ndarray], n: int = 80) -> float:
    """Mean distance between two stroke lists along their pen order (dynamic time warping of n points each)."""
    a, b = _seq(a, n), _seq(b, n)
    d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    D = np.full((n + 1, n + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            D[i, j] = d[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[-1, -1] / (2 * n))


def score(trace, items: list[list[np.ndarray]], n: int = 80, word: bool = False) -> np.ndarray:
    """DTW error of trace() on each item's rendered ink."""
    out = []
    for strokes in items:
        ink, real = render(strokes, word)
        t = [s for s in trace(ink) if len(s)]
        out.append(dtw(real, t, n) if t else np.inf)
    return np.array(out)


def main():
    from hw.model.cpar import trace as hindi
    from hw.model.ktrace import trace
    p = argparse.ArgumentParser()
    p.add_argument("--chars74k", type=Path, help="the Kannada/Hnd/Trj folder")
    p.add_argument("--sessions", type=Path, help="iPad session folder: the owner's Kannada words")
    p.add_argument("-n", type=int, default=300)
    a = p.parse_args()
    sets = {}
    if a.chars74k:
        files = sorted(a.chars74k.glob("Sample*/*.m"))
        random.Random(0).shuffle(files)
        sets["chars74k"] = ([s for s in (chars74k_strokes(f) for f in files[:a.n]) if s], 80)
    if a.sessions:
        from hw.sessions import load_sessions
        words = [[np.array([[q["x"], q["y"]] for q in st], float) for st in x.strokes if len(st) > 1]
                 for x in load_sessions(a.sessions) if x.script == "kannada" and x.kind != "free"]
        sets["owner"] = ([w for w in words if w], 200)
    for name, (items, n) in sets.items():
        for tname, fn in (("hindi tracer", hindi), ("kannada tracer", trace)):
            e = score(fn, items, n, word=name == "owner")
            print(f"{name:9} {tname:15} {len(e):4} items  good {np.mean(e < GOOD):.0%}  median {np.median(e):.2f} px")


if __name__ == "__main__":
    main()
