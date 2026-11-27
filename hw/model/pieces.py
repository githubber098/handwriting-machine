"""Piece-joining (spec 6.1 B): the owner's recorded common pairs and triplets, cut from the iPad samples.

Model A reads each sample with teacher forcing. Its attention gives each pen stroke a letter place, and a piece
is all the strokes of its letters, in their recorded order (spec 1). Whole pair and triplet prompts are pieces
as they are. Lengths are in pitch units.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from hw.model.data import Item, encode
from hw.model.strokes import from_offsets, to_offsets

MIN_INSTANCES = 3     # fewer recorded shapes repeat on every page and look like a font (spec 2)
WIDTH_RANGE = (0.8, 1.25)  # of the median width of a piece: wider or narrower cuts took a wrong stroke


def _spans(off: np.ndarray) -> list[tuple[int, int]]:
    ends = np.flatnonzero(off[:, 2] > 0.5) + 1
    starts = np.concatenate([[0], ends[:-1]])
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b > a]


def _raw_places(net, norm, it: Item) -> list[tuple[int, int, float]]:
    o = it.offsets.copy()
    o[:, :2] = (o[:, :2] - norm[:2]) / norm[2:]
    text = torch.from_numpy(encode(it.text)[None])
    with torch.no_grad():
        phi = net(torch.from_numpy(o[None]), text, text != 0).phi[0].numpy()  # row t predicts point t + 1
    pos = (phi * np.arange(phi.shape[1])).sum(1) / np.maximum(phi.sum(1), 1e-9)
    pos = np.concatenate([[pos[0]], pos[:-1]])
    return [(a, b, float(pos[a:b].mean())) for a, b in _spans(it.offsets)]


NEAR = 0.1  # pitch: a stroke that starts inside earlier ink and ends its middle this close goes with that ink


def fix_late(it: Item, places: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """A stroke that starts inside the ink drawn before it and has its middle near it (a t-bar, an i-dot, a touch-up) takes the place
    of the earlier stroke nearest its middle: the attention had already moved on to the next letter."""
    pts = np.cumsum(it.offsets[:, :2].astype(float), axis=0)
    out, spans, right = [], [], -np.inf
    for a, b, place in places:
        lo, hi = pts[a:b, 0].min(), pts[a:b, 0].max()
        mid = (lo + hi) / 2
        if out and lo < right and mid < right + NEAR:
            dist = [max(s_lo - mid, mid - s_hi, 0.0) for s_lo, s_hi in spans]
            k = len(dist) - 1 - int(np.argmin(dist[::-1]))  # the latest of the nearest strokes
            place = out[k][2]
        out.append((a, b, place))
        spans.append((lo, hi))
        right = max(right, hi)
    return out


def stroke_places(net, norm, it: Item) -> list[tuple[int, int, float]]:
    """(first point, end point, letter place) of each stroke."""
    return fix_late(it, _raw_places(net, norm, it))


def cut(it: Item, places, start: int, end: int) -> np.ndarray | None:
    """Offsets of the strokes of letters start to end - 1, in recorded order; None if there are none."""
    pts = np.cumsum(it.offsets[:, :2].astype(float), axis=0)
    strokes = [pts[a:b] for a, b, p in places if start - 0.5 <= p < end - 0.5]
    return to_offsets(strokes) if strokes else None


def _width(off: np.ndarray) -> float:
    return float(np.ptp(np.cumsum(off[:, 0])))


def build_store(net, norm, items: list[Item], keys: list[str], places=stroke_places) -> dict[str, list[np.ndarray]]:
    found: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for it in items:
        if it.text in found:
            found[it.text].append(it.offsets)
            continue
        hits = [(k, i) for k in keys for i in range(len(it.text)) if it.text.startswith(k, i)]
        if not hits:
            continue
        ps = places(net, norm, it)
        for k, i in hits:
            off = cut(it, ps, i, i + len(k))
            if off is not None:
                found[k].append(off)
    store = {}
    for k, inst in found.items():
        if len(inst) < MIN_INSTANCES:
            continue
        n = Counter(len(_spans(o)) for o in inst).most_common(1)[0][0]
        med = np.median([_width(o) for o in inst])
        keep = [o for o in inst if len(_spans(o)) == n and WIDTH_RANGE[0] * med <= _width(o) <= WIDTH_RANGE[1] * med]
        if len(keep) >= MIN_INSTANCES:
            store[k] = keep
    return store


def save_store(store: dict, path: Path, ckpt_mtime: float) -> None:
    data = {"ckpt_mtime": ckpt_mtime, "pieces": {k: [o.tolist() for o in v] for k, v in store.items()}}
    Path(path).write_text(json.dumps(data))


def load_store(path: Path) -> tuple[dict[str, list[np.ndarray]], float]:
    data = json.loads(Path(path).read_text())
    return {k: [np.array(o, np.float32) for o in v] for k, v in data["pieces"].items()}, data["ckpt_mtime"]


def choose(word: str, store: dict, rng) -> list[tuple[int, int, np.ndarray]]:
    """(start, end, offsets) of recorded pieces for the word: left to right, a triplet before a pair, no overlap.

    Each piece is a random recorded instance, so the same pair does not look the same every time.
    """
    out, i = [], 0
    while i < len(word):
        for n in (3, 2):
            key = word[i:i + n]
            if len(key) == n and key in store:
                inst = store[key]
                out.append((i, i + n, inst[int(rng.integers(len(inst)))]))
                i += n
                break
        else:
            i += 1
    return out
