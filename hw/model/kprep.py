"""Training data for model K (Kannada spec 3), saved in the BRUSH npz layout (read with brush.items).

1. Chars74K KannadaHnd: 8,968 aksharas drawn on a tablet, with their real pen order (cite de Campos et al. 2009).
2. IIIT-INDIC-HW-WORDS Kannada: 73,517 word scans (research use), traced with `ktrace`.
3. Font words: the corpus words in the owner's chosen fonts (SIL OFL), traced with `ktrace`.
All come at the owner's size: (height, step) from `cpar.owner_scale` of the owner's Kannada words.
"""
import json
import random
import re
import signal
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from hw.model.brush import MAX_POINTS
from hw.model.cpar import _resample
from hw.model.data import KAN_VOCAB
from hw.model.fontwords import render, save
from hw.model.iiit import SLOW
from hw.model.ktrace import scan_ink, trace
from hw.model.ktrace_score import chars74k_strokes
from hw.model.strokes import simplify, to_offsets

C74_BAD = {8}  # drawn as ೠ, but the map says ಖೊ


def scaled(strokes: list[np.ndarray], height: float, step: float) -> list[np.ndarray]:
    """Strokes in pitch units: the 10-90 percentile height is `height`, points `step` apart (as cpar.glyph_strokes)."""
    if not strokes:
        return []
    ys = np.concatenate(strokes)[:, 1]
    r = float(np.percentile(ys, 90) - np.percentile(ys, 10)) or float(np.ptp(ys)) or 1.0
    return [_resample(s * (height / r), step) for s in strokes]


def _item(text: str, strokes: list[np.ndarray], key: str):
    if not strokes:
        return None
    off = to_offsets(simplify(strokes))
    return (text, off, key) if len(off) <= MAX_POINTS else None


def chars74k_labels(labels: list[str]) -> dict[int, str]:
    """Class number to text: without the "Nothing" classes, class 8, and the second class of a repeated label
    (the map gives ೃ twice for each consonant; the second is likely ೄ)."""
    out, seen = {}, set()
    for n, t in enumerate(labels, 1):
        if n in C74_BAD or t in seen or not t or not all(c in KAN_VOCAB for c in t):
            continue
        seen.add(t)
        out[n] = t
    return out


def prep_chars74k(trj: Path, labels: Path, out: Path, height: float, step: float) -> dict:
    """Every trajectory of a known class."""
    names = chars74k_labels(json.loads(labels.read_text(encoding="utf-8")))
    items, skipped = [], 0
    for f in sorted(trj.glob("Sample*/*.m")):
        n = int(f.parent.name[6:])
        it = _item(names[n], scaled(chars74k_strokes(f), height, step), f"c74/{f.stem}") if n in names else None
        skipped += it is None
        if it:
            items.append(it)
    save(items, out, height)
    return {"aksharas": len(items), "skipped": skipped}


def _slow(*_):
    raise TimeoutError


def _traced(job: tuple, height: float, step: float):
    """(text, offsets, key) for one (text, ink loader, key), or None. A scan slower than SLOW is skipped."""
    text, load, key = job
    signal.signal(signal.SIGALRM, _slow)
    signal.alarm(SLOW)
    try:
        ink = load()
        strokes = scaled(trace(ink), height, step) if ink.size else []
    except TimeoutError:
        print("slow scan skipped:", key, flush=True)
        return None
    finally:
        signal.alarm(0)
    return _item(text, strokes, key)


class _Scan:  # a picklable loader, so the worker reads the file
    def __init__(self, path: Path):
        self.path = path

    def __call__(self):
        return scan_ink(self.path.read_bytes())


class _Font:
    def __init__(self, word: str, font: str, seed: int):
        self.word, self.font, self.seed = word, font, seed

    def __call__(self):
        return render(self.word, Path(self.font), random.Random(self.seed))


def _run(jobs: list, out: Path, height: float, step: float, workers: int | None) -> dict:
    with Pool(workers) as pool:
        got = list(pool.imap(partial(_traced, height=height, step=step), jobs, chunksize=32))
    items = [r for r in got if r]
    save(items, out, height)
    return {"words": len(items), "skipped": len(got) - len(items)}


def iiit_jobs(root: Path, limit: int | None = None) -> list:
    """(text, loader, key) for each scan in root/train.txt whose text model K can write."""
    jobs = []
    for line in (root / "train.txt").read_text(encoding="utf-8").splitlines()[:limit]:
        path, _, text = line.partition(" ")
        text = text.strip()
        if text and all(c in KAN_VOCAB for c in text):
            jobs.append((text, _Scan(root / path), f"iiitk/{Path(path).stem}"))
    return jobs


def top_words(text: str, n: int) -> list[str]:
    """The n most common Kannada words that model K can write."""
    words = Counter(w for w in re.findall(r"[ಀ-೿]+", text) if all(c in KAN_VOCAB for c in w))
    return [w for w, _ in words.most_common(n)]


def font_jobs(text: str, fonts: list[Path], n: int, per: int) -> list:
    rng = random.Random(0)
    return [(w, _Font(w, str(f), rng.randrange(1 << 30)), f"kfont/{f.stem}/{w}")
            for w in top_words(text, n) for f in rng.sample(fonts, min(per, len(fonts)))]


def prep_iiit(root: Path, out: Path, height: float, step: float, workers: int | None = None,
              limit: int | None = None) -> dict:
    return _run(iiit_jobs(root, limit), out, height, step, workers)


def prep_fonts(text: str, fonts: list[Path], out: Path, height: float, step: float, n: int = 20_000, per: int = 2,
               workers: int | None = None) -> dict:
    return _run(font_jobs(text, fonts, n, per), out, height, step, workers)


def jitter(strokes: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """The word with a smooth random size, baseline shift and slant along x: about one change per akshara.

    Font words had one slant and width per word, so model K wrote neat, even letters: a font look (owner, sheet 4,
    2026-12-15). Knots every 0.5 word heights, linear between them."""
    pts = np.concatenate(strokes)
    lo, hi = np.percentile(pts[:, 1], [10, 90])
    h, mid = max(hi - lo, 1e-6), (lo + hi) / 2
    knots = np.arange(pts[:, 0].min(), pts[:, 0].max() + 0.5 * h, 0.5 * h)
    size, lift, slant = (rng.uniform(a, b, len(knots)) for a, b in ((0.75, 1.25), (-0.12, 0.12), (-0.3, 0.3)))
    out = []
    for s in strokes:
        x, y = s[:, 0], s[:, 1] - mid
        k, b, t = (np.interp(x, knots, v) for v in (size, lift, slant))
        out.append(np.column_stack([x + t * y * k, mid + y * k + b * h]))  # no pen wobble: it made words shaky (owner, run 8)
    return out


def drop_specks(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """The strokes without specks: a stroke far from all other ink and shorter than the word is high, such as scan
    dirt or the dash of a ruled line in an IIIT trace (8% of the scan traces had such a dash, 2026-12-16)."""
    pts = np.concatenate(strokes)
    lo, hi = np.percentile(pts[:, 1], [10, 90])
    h = max(hi - lo, 1e-6)
    keep = []
    for i, s in enumerate(strokes):
        rest = [o for j, o in enumerate(strokes) if j != i]
        short = np.ptp(s, 0).max() < 0.8 * h
        if short and rest:
            gap = np.sqrt(((s[:, None, :] - np.concatenate(rest)[None, :, :]) ** 2).sum(-1)).min()
            if gap > 0.6 * h:
                continue
        keep.append(s)
    return keep or strokes


def remade(items: list, fn) -> list:
    """The items with fn applied to their strokes (Item from hw.model.data)."""
    from hw.model.data import Item
    from hw.model.strokes import from_offsets
    return [Item(i.text, to_offsets(fn(from_offsets(i.offsets))), i.key) for i in items]


def _shape(item, fonts):
    from hw.model.kshape import distance
    from hw.model.strokes import from_offsets
    return distance(from_offsets(item.offsets), item.text, fonts)


def clean_iiit(src: Path, out: Path, fonts: list[Path], limit: float, workers: int | None = None) -> dict:
    """The scan traces without specks, and only those that look like their word in a font at least as much as the
    owner's words do (kshape distance at most limit). 68% were worse than the owner's 80th percentile: many ottu
    words were knots of strokes, and the ottus model K learned from them were hard to read (owner, 2026-12-16)."""
    from hw.model.brush import items as npz_items
    from hw.model.fontwords import save
    its = remade(npz_items(src), drop_specks)
    with Pool(workers) as pool:
        ds = pool.map(partial(_shape, fonts=fonts), its, chunksize=64)
    keep = [(i.text, i.offsets, i.key) for i, d in zip(its, ds) if d <= limit]
    with np.load(src) as f:
        save(keep, out, float(f["scale"]))
    return {"words": len(keep), "dropped": len(its) - len(keep)}


def rare_cover(fonts: list, others: list, need: int) -> list:
    """The font items needed so that each akshara (hw.units) has about `need` samples with the others.

    Model K's fonts are print fonts (model H's are handwriting fonts such as Kalam), and with all 25,000 font words
    model K wrote print shapes (owner, runs 4 to 8). So font words only fill in the aksharas the scans and the
    owner's words seldom have."""
    from hw.units import units
    count = Counter(u for i in others for u in set(units(i.text)))
    keep = []
    for i in fonts:
        us = set(units(i.text))
        if any(count[u] < need for u in us):
            keep.append(i)
            count.update(us)
    return keep
