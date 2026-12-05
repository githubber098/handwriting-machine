"""CPAR-2012 Devanagari character scans traced into pen paths, to pretrain model H.

CPAR-2012 (Kumar, figshare, doi:10.6084/m9.figshare.25835629) is CC BY 4.0. It stays in data/cpar/.
The scans have no pen order, so the order is a guess: strokes go left to right, near-vertical strokes
go top to bottom, and the headline comes last, as in the owner's samples (66 of 70 headlines last).
The same tracer reads the owner's notebook words: removing the headline also separates the letters.
"""
from pathlib import Path

import cv2
import numpy as np

from hw.model.strokes import simplify, to_offsets

CLASSES = dict(zip(range(11, 60), [
    "अ", "आ", "इ", "ई", "उ", "ऊ", "ऋ", "ए", "ऐ", "ओ", "औ", "अं", "अः",
    "क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ", "ञ", "ट", "ठ", "ड", "ढ", "ण",
    "त", "थ", "द", "ध", "न", "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "ष", "स", "श", "ह",
    "क्ष", "त्र", "ज्ञ"]))  # class folder -> text; checked by eye on the scans (53 ष, 54 स, 55 श)
SIZE = 128  # the 32 px scans are traced at 4x
SPUR = 6  # px: shorter loose ends are thinning noise
TURN = -0.7  # a stroke goes on through a junction unless it must turn back more than about 135 degrees
MIN_STROKE = 8  # px: shorter strokes are bits of a junction
_NB = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # P2..P9, clockwise from north


def load_ink(path: Path) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None or not g.size:  # a few files in the set do not open
        return np.zeros((SIZE, SIZE), bool)
    g = cv2.GaussianBlur(cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), (5, 5), 0)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink > 0


def thin(ink: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: a one-pixel-wide skeleton."""
    im = np.pad(ink.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(im, (-dy, -dx), (0, 1)) for dy, dx in _NB]
            b = sum(p)
            a = sum((p[k] == 0) & (p[(k + 1) % 8] == 1) for k in range(8))
            if step == 0:
                c = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                c = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            drop = (im == 1) & (b >= 2) & (b <= 6) & (a == 1) & c
            if drop.any():
                im[drop] = 0
                changed = True
        if not changed:
            return im[1:-1, 1:-1].astype(bool)


def _branches(sk: np.ndarray) -> list[np.ndarray]:
    """Pixel chains (x, y) between ends and junctions; a closed loop is one chain."""
    pts = {(int(y), int(x)) for y, x in zip(*np.nonzero(sk))}
    def linked(p, dy, dx):  # m-adjacency: a diagonal step counts only when no straight two-step path exists
        q = (p[0] + dy, p[1] + dx)
        return q in pts and not (dy and dx and ((p[0] + dy, p[1]) in pts or (p[0], p[1] + dx) in pts))
    nb = {p: [(p[0] + dy, p[1] + dx) for dy, dx in _NB if linked(p, dy, dx)] for p in pts}
    nodes = {p for p in pts if len(nb[p]) != 2}
    used, out = set(), []

    def walk(a, b):
        chain = [a, b]
        used.add(frozenset((a, b)))
        while chain[-1] not in nodes:
            nxt = [q for q in nb[chain[-1]] if frozenset((chain[-1], q)) not in used]
            if not nxt:
                break
            used.add(frozenset((chain[-1], nxt[0])))
            chain.append(nxt[0])
        return chain

    for a in sorted(nodes):
        for b in nb[a]:
            if frozenset((a, b)) not in used:
                out.append(walk(a, b))
    for a in sorted(pts):  # loops with no end or junction
        for b in nb[a]:
            if frozenset((a, b)) not in used:
                out.append(walk(a, b))
    ends = {p for p in pts if len(nb[p]) == 1}
    keep = [c for c in out if len(c) > 2 or not (set(c) <= nodes)]  # drop steps inside a junction clump
    if len(keep) > 1:  # loose ends shorter than SPUR are noise, unless they are all there is
        keep = [c for c in keep if len(c) >= SPUR or not ({c[0], c[-1]} & ends)] or keep
    return [np.array([(x, y) for y, x in c], float) for c in keep]


def _direction(c: np.ndarray, at_end: bool) -> np.ndarray:
    seg = c[-5:] if at_end else c[:5][::-1]
    v = seg[-1] - seg[0]
    return v / (np.hypot(*v) or 1)


def _orient(c: np.ndarray) -> np.ndarray:
    """Near-vertical chains go top to bottom; others go left to right."""
    d = c[-1] - c[0]
    if abs(d[1]) > abs(d[0]):
        return c if d[1] >= 0 else c[::-1]
    return c if d[0] >= 0 else c[::-1]


HEAD_BAND = 4  # px: rows this near the headline row belong to the headline
HEAD_GAP = 10  # px: a wider gap in the headline is a pen lift
HEAD_BEND = 2.0  # px: most of a headline is this near a straight line


def _headline(sk: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """(skeleton without the headline, headline strokes left to right). The headline is the row in the
    upper 60% of the ink with the most skeleton pixels, when it spans at least 35% of the ink width
    and is nearly straight.
    A matra above the headline does not hide it, and the letters under it come apart."""
    ys, xs = np.nonzero(sk)
    if not len(ys):
        return sk, []
    top, h, w = ys.min(), np.ptp(ys) or 1, np.ptp(xs) or 1
    counts = np.convolve(sk.sum(1), np.ones(2 * HEAD_BAND + 1), "same")
    upper = counts[top:top + int(0.6 * h) + 1]
    row = top + int(np.argmax(upper))
    band = np.zeros_like(sk)
    band[max(row - HEAD_BAND, 0):row + HEAD_BAND + 1] = True
    cols = np.flatnonzero((sk & band).any(0))
    if len(cols) < 0.35 * w:
        return sk, []
    by, bx = np.nonzero(sk & band)
    line = np.array([(x, np.median(by[bx == x])) for x in cols], float)
    fit = np.polyval(np.polyfit(line[:, 0], line[:, 1], 1), line[:, 0])
    if np.percentile(np.abs(line[:, 1] - fit), 75) > HEAD_BEND:  # the top of a loop; junctions bend a few columns
        return sk, []
    cuts = np.flatnonzero(np.diff(cols) > HEAD_GAP) + 1
    return sk & ~band, [seg for seg in np.split(line, cuts) if np.ptp(seg[:, 0]) >= HEAD_GAP]


def trace(ink: np.ndarray) -> list[np.ndarray]:
    """Strokes (x, y) in pixels, in a guessed pen order: the letters left to right, then the headline."""
    sk, head = _headline(thin(ink))
    chains = _branches(sk)
    if not chains:
        return [_smooth(s) for s in head]
    rest = chains
    strokes = []
    while rest:
        first = min(rest, key=lambda k: _orient(k)[0][0])  # the leftmost start next
        rest = [k for k in rest if k is not first]
        stroke = [_orient(first)]
        while True:  # go on through a junction, by the straightest way
            end, d = stroke[-1][-1], _direction(stroke[-1], True)
            best = None
            for k in rest:
                for cand in (k, k[::-1]):
                    if np.hypot(*(cand[0] - end)) <= 2.5:
                        turn = float(d @ _direction(cand, False))
                        if turn > TURN and (best is None or turn > best[0]):
                            best = (turn, k, cand)
            if best is None:
                break
            rest = [k for k in rest if k is not best[1]]
            stroke.append(best[2])
        strokes.append(np.concatenate(stroke))
    strokes = [s for s in strokes if np.hypot(*np.diff(s, axis=0).T).sum() >= MIN_STROKE] or strokes
    strokes = _join_headline(strokes, head) + _dots(ink, strokes)
    strokes.sort(key=lambda s: s[:, 0].min())
    return [_smooth(s) for s in strokes + head]


def _join_headline(strokes: list[np.ndarray], head: list[np.ndarray]) -> list[np.ndarray]:
    """A stroke end that the headline band cut off goes on to the headline, as the pen did."""
    if not head:
        return strokes
    line = np.concatenate(head)
    x0, x1 = line[:, 0].min() - 3, line[:, 0].max() + 3
    fit = np.polyfit(line[:, 0], line[:, 1], 1)  # the straight line: stems pull the column medians down
    out = []
    for s in strokes:
        for at_end in (False, True):
            x, y = s[-1] if at_end else s[0]
            hy = float(np.polyval(fit, x))
            if x0 <= x <= x1 and 0 < abs(y - hy) <= 2 * HEAD_BAND + 2:  # the band and thinning both cut the stem
                p = np.array([[x, hy]])
                s = np.vstack([s, p]) if at_end else np.vstack([p, s])
        out.append(s)
    return out


def _dots(ink: np.ndarray, strokes: list[np.ndarray]) -> list[np.ndarray]:
    """A short stroke for each ink part that no stroke passes through: the anusvara and nukta dots, which
    thinning makes too short to keep."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hit = set()
    for s in strokes:
        p = np.round(s).astype(int)
        p = p[(p[:, 0] >= 0) & (p[:, 0] < ink.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < ink.shape[0])]
        hit |= set(lab[p[:, 1], p[:, 0]].tolist())
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if i in hit or area < 4:  # smaller is scan noise
            continue
        cy = y + h / 2
        out.append(np.array([[x + w * 0.25, cy], [x + w * 0.75, cy]], float))
    return out


def _smooth(s: np.ndarray) -> np.ndarray:
    if len(s) < 3:
        return s
    k = np.ones(3) / 3
    out = s.copy()
    out[1:-1] = np.stack([np.convolve(s[:, i], k, "valid") for i in range(2)], 1)
    return out


def _resample(s: np.ndarray, step: float) -> np.ndarray:
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(s, axis=0).T))])
    if d[-1] < step:
        return s[[0, -1]] if d[-1] > 0 else s[:1]
    at = np.append(np.arange(0, d[-1], step), d[-1])
    return np.stack([np.interp(at, d, s[:, i]) for i in range(2)], 1)


def glyph_strokes(ink: np.ndarray, height: float, step: float) -> list[np.ndarray]:
    """Traced strokes in pitch units: the 10-90 percentile height is `height`, points `step` apart."""
    strokes = trace(ink)
    if not strokes:
        return []
    ys = np.concatenate(strokes)[:, 1]
    r = float(np.percentile(ys, 90) - np.percentile(ys, 10)) or float(np.ptp(ys)) or 1.0
    return [_resample(s * (height / r), step) for s in strokes]


def owner_scale(items) -> tuple[float, float]:
    """(median 10-90 percentile word height, median point step inside a stroke) of the owner's items, in pitch."""
    ys = [np.cumsum(i.offsets[:, 1]) for i in items if " " not in i.text.strip()]
    height = float(np.median([np.percentile(y, 90) - np.percentile(y, 10) for y in ys]))
    steps = np.concatenate([np.hypot(*i.offsets[1:, :2].T)[i.offsets[:-1, 2] == 0] for i in items])
    return height, float(np.median(steps))


def prep(src: Path, out: Path, height: float, step: float) -> dict:
    """Every scan under src/<class>/ as an item, saved in the BRUSH npz layout (read it with brush.items)."""
    seqs, texts, keys = [], [], []
    skipped = 0
    for folder in sorted(p for p in src.iterdir() if p.is_dir() and p.name.isdigit() and int(p.name) in CLASSES):
        for f in sorted(folder.glob("*.tif*")):
            strokes = glyph_strokes(load_ink(f), height, step)
            if not strokes:
                skipped += 1
                continue
            seqs.append(to_offsets(simplify(strokes)))
            texts.append(CLASSES[int(folder.name)])
            keys.append(f"cpar/{folder.name}/{f.stem}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, points=np.concatenate(seqs) if seqs else np.zeros((0, 3), np.float32),
             starts=np.cumsum([0] + [len(s) for s in seqs]), texts=np.array(texts, str),
             keys=np.array(keys, str), scale=height)
    return {"glyphs": len(seqs), "skipped": skipped}
