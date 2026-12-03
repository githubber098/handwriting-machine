"""Word boxes for Devanagari pages, built from the OCR word boxes (Apple Vision) and fitted to the ink.

The gap rule in ink.py fails on Hindi: gaps inside a word (up to 0.38 pitch) and between words (down to
0.07 pitch) overlap. Vision separated all 20 merged word pairs on pages 8 and 9. Its boxes are wider than
the ink, so a box here is the ink between two cut columns, never Vision's own box. Hindi hangs below its
ruled line, so small marks (matras, dots) join the nearest word by position, not by the ruled line.
"""
import cv2
import numpy as np

from hw.notebook.ink import MIN_PART, TALL

SMALL = 0.35  # pitch: a part shorter than this is a matra, a dot or a danda piece, not a word body
SAME_LINE = 0.5  # pitch: OCR words with centers this near in y are on one text line
CUT_WINDOW = 0.2  # pitch: a cut between two words moves to the column with least ink within this distance
NEAR = 1.0  # pitch: a small mark farther than this from every word is dropped
PUNCT = set("।|,.?!:;-")


def _lines(tokens: list[dict], pitch: float) -> list[list[dict]]:
    """OCR words grouped into text lines, each left to right. A punctuation token joins the word before it."""
    lines: list[list[dict]] = []
    for t in sorted(tokens, key=lambda t: t["box"][1] + t["box"][3] / 2):
        cy = t["box"][1] + t["box"][3] / 2
        if lines and abs(cy - np.mean([u["box"][1] + u["box"][3] / 2 for u in lines[-1]])) < SAME_LINE * pitch:
            lines[-1].append(t)
        else:
            lines.append([t])
    out = []
    for line in lines:
        merged: list[dict] = []
        for t in sorted(line, key=lambda t: t["box"][0]):
            text = t["text"].strip()
            if merged and text and set(text) <= PUNCT:
                m = merged[-1]
                x0, y0 = min(m["box"][0], t["box"][0]), min(m["box"][1], t["box"][1])
                x1 = max(m["box"][0] + m["box"][2], t["box"][0] + t["box"][2])
                y1 = max(m["box"][1] + m["box"][3], t["box"][1] + t["box"][3])
                merged[-1] = {"text": m["text"] + text, "box": [x0, y0, x1 - x0, y1 - y0]}
            elif text:
                merged.append({"text": text, "box": list(t["box"])})
        if merged:
            out.append(merged)
    return out


def _cuts(line: list[dict], ink: np.ndarray, band: tuple[int, int], pitch: float) -> list[int]:
    """One cut column between each two neighbour words: the column with least ink near the middle of their gap."""
    prof = ink[band[0]:band[1]].sum(0)
    out = []
    for a, b in zip(line, line[1:]):
        mid = (a["box"][0] + a["box"][2] + b["box"][0]) / 2
        r = int(CUT_WINDOW * pitch)
        cols = np.arange(max(int(mid) - r, 0), min(int(mid) + r + 1, ink.shape[1]))
        if not len(cols):
            out.append(int(mid))
            continue
        v = prof[cols]
        best = cols[v == v.min()]
        out.append(int(best[np.argmin(np.abs(best - mid))]))
    return out


def _cut_tall(ink: np.ndarray, ruled_ys, pitch: float) -> np.ndarray:
    """Ink with each part taller than TALL pitch cut at the ruled lines inside it: a stroke that touches
    the line below must not join two text lines into one word."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    cut = ink.copy()
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if h > TALL * pitch:
            for r in (int(round(v)) for v in ruled_ys if y < v < y + h):
                cut[r - 1:r + 2, x:x + w] &= lab[r - 1:r + 2, x:x + w] != i
    return cut


def words_from_tokens(ink: np.ndarray, tokens: list[dict], pitch: float, ruled_ys=()) -> list[dict]:
    """Label-file word boxes ({x, y, w, h, strike, text}) from an ink mask and OCR words ({text, box})."""
    ink = _cut_tall(ink, ruled_ys, pitch)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    lines = _lines(tokens, pitch)
    bands = [(int(min(t["box"][1] for t in ln)), int(max(t["box"][1] + t["box"][3] for t in ln))) for ln in lines]
    cuts = [_cuts(ln, ink, bd, pitch) for ln, bd in zip(lines, bands)]
    groups: dict[tuple[int, int], list[np.ndarray]] = {}  # (line, word) -> pixel arrays (x, y)
    small, lost = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < (MIN_PART * pitch) ** 2:
            continue
        if h < SMALL * pitch:
            small.append(i)
            continue
        over = [max(0, min(y + h, b1) - max(y, b0)) for b0, b1 in bands]
        if not over or max(over) < 0.3 * h:
            lost.append(i)
            continue
        li = int(np.argmax(over))
        ys, xs = np.nonzero(lab == i)
        word = np.searchsorted(cuts[li], xs, side="right")
        for k in np.unique(word):
            groups.setdefault((li, int(k)), []).append(np.stack([xs[word == k], ys[word == k]], 1))

    def bbox(pts):
        p = np.concatenate(pts)
        return p[:, 0].min(), p[:, 1].min(), p[:, 0].max() + 1, p[:, 1].max() + 1

    boxes = {k: bbox(v) for k, v in groups.items()}
    for i in small:  # a matra or dot joins a word on its OCR line, over or under it, else the nearest word
        x, y, w, h, _ = stats[i]

        def dist(b):
            dx = max(b[0] - (x + w), x - b[2], 0)
            dy = max(b[1] - (y + h), y - b[3], 0)
            return (dx > 0, np.hypot(dx, dy))
        if not boxes:
            continue
        # The OCR line that covers the mark wins: a descender of the line above sits nearer the word below.
        over = [max(0, min(y + h, b1) - max(y, b0)) for b0, b1 in bands]
        cand = [k for k in boxes if over and max(over) > 0 and k[0] == int(np.argmax(over))] or list(boxes)
        k = min(cand, key=lambda k: dist(boxes[k]))
        if dist(boxes[k])[1] <= NEAR * pitch:
            ys, xs = np.nonzero(lab == i)
            groups[k].append(np.stack([xs, ys], 1))
    out = []
    for (li, k) in sorted(groups):
        x0, y0, x1, y1 = bbox(groups[(li, k)])
        out.append({"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0), "strike": None,
                    "text": lines[li][k]["text"] if k < len(lines[li]) else ""})
    for i in lost:  # ink on no OCR line: kept for the owner to check, never dropped
        x, y, w, h, _ = stats[i]
        out.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "strike": None, "text": "", "unsure": True})
    return out
