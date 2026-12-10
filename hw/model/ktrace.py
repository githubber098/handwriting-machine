"""Kannada tracer: ink to pen strokes in a guessed human pen order (model K, 2026-12-10).

Tuned against real Kannada pen paths: Chars74K KannadaHnd (8,968 aksharas drawn on a tablet) and the owner's
iPad words. Kannada has no headline and few straight stems, so the Hindi headline and stem rules of
`cpar.trace` are not used. On 900 Chars74K aksharas, 48% of traces are within 4 px of the human path
(DTW), against 19% for `cpar.trace`; on the owner's first 16 words, 44% against 19%.

What the human paths showed:
- Thinning turns one crossing into two near junctions, and a cusp (the pen goes down and back up) into a
  junction with a short stub. Near junctions are merged and stubs are dropped, so a stroke goes on through.
- 85% of strokes start at their left end; 90% of closed loops go counterclockwise from the top left.
- Strokes come left to right by their mean x (82% of stroke pairs in the human order).
"""
import cv2
import numpy as np

from hw.model.cpar import MIN_STROKE, NEAR, TURN, _branches, _dots, _smooth, thin

SKIP, SPAN = 3, 8  # points: the direction at a chain end is measured this far from the junction blob
JUNCTION = 1.5  # junctions nearer than this many ink widths are one crossing
STUB = 2.5  # a loose end shorter than this many ink widths at a junction is a cusp tip or a spur
LOOP_GAP = 0.1  # a stroke whose ends are nearer than this share of its length is a closed loop
LOOP_START = 120.0  # degrees from the centre (0 = right, 90 = top): where a loop starts
# The next stroke starts this many ink widths or less from where the last one ended: the pen stays down. The owner's
# words had 3 more pen lifts than the owner (median, 106 words); with 3 there are 2 more, at the same DTW (2026-12-10).
JOIN = 3.0


def _length(c: np.ndarray) -> float:
    return float(np.hypot(*np.diff(c, axis=0).T).sum())


def _out(c: np.ndarray) -> np.ndarray:
    """Unit direction leaving c's start, measured past the junction blob."""
    k = min(len(c) - 1, SKIP + SPAN)
    j = min(SKIP, max(k - 2, 0))
    v = c[k] - c[j]
    return v / (np.hypot(*v) or 1)


def drop_stubs(chains: list[np.ndarray], stub: float) -> list[np.ndarray]:
    """Chains without the short loose ends at junctions."""
    if len(chains) < 2:
        return chains
    ends = np.array([c[k] for c in chains for k in (0, -1)])

    def degree(p):
        return int((np.hypot(*(ends - p).T) <= NEAR).sum())
    out = [c for c in chains if not (_length(c) < stub and min(degree(c[0]), degree(c[-1])) == 1
                                    and max(degree(c[0]), degree(c[-1])) >= 3)]
    return out or chains


def merge_junctions(chains: list[np.ndarray], radius: float) -> list[np.ndarray]:
    """Junctions within `radius` become one point; the short chain between two of them goes."""
    ends = np.array([c[k] for c in chains for k in (0, -1)])
    deg = np.array([(np.hypot(*(ends - p).T) <= NEAR).sum() for p in ends])
    keep = [i for i, c in enumerate(chains) if not (_length(c) < radius and deg[2 * i] >= 2 and deg[2 * i + 1] >= 2)]
    junctions = ends[deg >= 2]
    root = list(range(len(junctions)))

    def find(a):
        while root[a] != a:
            a = root[a]
        return a
    for a in range(len(junctions)):
        for b in range(a):
            if np.hypot(*(junctions[a] - junctions[b])) <= radius:
                root[find(a)] = find(b)
    groups: dict[int, list] = {}
    for a in range(len(junctions)):
        groups.setdefault(find(a), []).append(junctions[a])
    centres = np.array([np.mean(g, 0) for g in groups.values()]) if groups else np.zeros((0, 2))
    out = []
    for i in keep:
        c = chains[i]
        for at_end, k in ((False, 2 * i), (True, 2 * i + 1)):
            if deg[k] >= 2 and len(centres):
                d = np.hypot(*(centres - (c[-1] if at_end else c[0])).T)
                m = int(d.argmin())
                if d[m] <= radius:
                    c = np.vstack([c, centres[m]]) if at_end else np.vstack([centres[m], c])
        out.append(c)
    return out


def trails(chains: list[np.ndarray], turn: float = TURN) -> list[np.ndarray]:
    """Strokes that use each chain once: from the leftmost free end, on through each junction by the straightest
    way. A junction with only one way on is always passed (a cusp)."""
    rest, out = list(chains), []

    def same(a, b):
        return a is b or (len(a) == len(b) and (np.array_equal(a, b) or np.array_equal(a, b[::-1])))

    def at(p):
        return [c for r in rest for c in (r, r[::-1]) if np.hypot(*(c[0] - p)) <= 1.0]
    while rest:
        ends = [c for r in rest for c in (r, r[::-1]) if len(at(c[0])) == 1]
        first = min(ends or [c for r in rest for c in (r, r[::-1])], key=lambda c: c[0][0])
        rest = [r for r in rest if not same(r, first)]
        stroke = [first]
        while True:
            d = -_out(stroke[-1][::-1])
            ways = at(stroke[-1][-1])
            best = max(ways, key=lambda c: float(d @ _out(c)), default=None)
            if best is None or (len(ways) > 1 and float(d @ _out(best)) <= turn):
                break
            rest = [r for r in rest if not same(r, best)]
            stroke.append(best[1:])
        out.append(np.concatenate(stroke))
    return out


def loop_start(s: np.ndarray) -> np.ndarray:
    """An open stroke starts at its left end; a closed one at its top left, going counterclockwise."""
    if _length(s) < 20 or np.hypot(*(s[0] - s[-1])) > LOOP_GAP * _length(s):
        return s if s[0][0] <= s[-1][0] else s[::-1]
    u = np.array([np.cos(np.radians(LOOP_START)), -np.sin(np.radians(LOOP_START))])  # image y points down
    k = int(np.argmax((s - s.mean(0)) @ u))
    s = np.vstack([s[k:], s[1:k + 1]]) if k else s
    x, y = s[:, 0], s[:, 1]
    return s[::-1] if np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) > 0 else s  # > 0: clockwise on screen


def _uncovered(ink: np.ndarray, strokes: list[np.ndarray], pieces: list[np.ndarray], width: float) -> list[np.ndarray]:
    """The dropped pieces that no stroke covers: on thick ink a short stub can be a real part (the bar of ಕ)."""
    cover = np.zeros(ink.shape, np.uint8)
    for s in strokes:
        cv2.polylines(cover, [np.round(s).astype(np.int32)], False, 1, max(1, int(round(width))))
    out = []
    for c in pieces:
        p = np.clip(np.round(c).astype(int), 0, np.array(ink.shape[::-1]) - 1)
        if (cover[p[:, 1], p[:, 0]] == 0).mean() > 0.5:
            out.append(c)
            cv2.polylines(cover, [p.astype(np.int32)], False, 1, max(1, int(round(width))))
    return out


def trace(ink: np.ndarray) -> list[np.ndarray]:
    """Strokes (x, y) in pixels, in a guessed human pen order."""
    sk = thin(ink)
    width = max(2.0, float(ink.sum()) / max(int(sk.sum()), 1))  # ink area over skeleton length
    chains = _branches(sk)
    if not chains:
        return []
    kept = drop_stubs(chains, max(6.0, STUB * width))
    strokes = trails(merge_junctions(kept, max(4.0, JUNCTION * width)))
    short = [s for s in strokes if _length(s) < max(MIN_STROKE, 2 * width)]
    strokes = [s for s in strokes if _length(s) >= max(MIN_STROKE, 2 * width)] or strokes
    dropped = [c for c in chains if not any(c is k for k in kept)] + (short if len(strokes) < len(short) + len(strokes) else [])
    strokes += _uncovered(ink, strokes, dropped, width)
    strokes = [loop_start(s) for s in strokes + _dots(ink, strokes)]
    strokes.sort(key=lambda s: s[:, 0].mean())
    out = strokes[:1]
    for s in strokes[1:]:
        if np.hypot(*(s[0] - out[-1][-1])) <= JOIN * width:
            out[-1] = np.vstack([out[-1], s])
        else:
            out.append(s)
    return [_smooth(s) for s in out]


def scan_ink(img: bytes) -> np.ndarray:
    """Ink mask of an IIIT Kannada word scan, cut to the ink: `iiit.ink_of`, without box frames and ruled lines.

    Many Kannada scans have a box around the word or a ruled line under it, which the tracer took for strokes.
    """
    from hw.model.iiit import MIN_INK, _page_edge
    g = cv2.GaussianBlur(cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_GRAYSCALE), (3, 3), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    h, w = m.shape
    # A straight run longer than a third of the scan and 1.5 scan heights is a ruled line, even where letters
    # touch it; a straight run down most of the scan is a frame side.
    line = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, max(w // 3, int(1.5 * h))), np.uint8))
    side = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(int(0.8 * h), 1), 1), np.uint8))
    m[(cv2.dilate(line, np.ones((3, 1), np.uint8)) > 0) | (cv2.dilate(side, np.ones((1, 3), np.uint8)) > 0)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)

    def frame(s):  # as wide or tall as most of the scan, and it fills little of its box
        return (s[2] >= 0.6 * w or s[3] >= 0.9 * h) and s[4] < 0.08 * s[2] * s[3]
    keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= MIN_INK and not _page_edge(st[i], w, h)
                         and not frame(st[i])])
    ys, xs = np.nonzero(keep)
    return keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else keep[:0, :0]
