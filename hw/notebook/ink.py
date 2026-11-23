"""Find the ink on a page and propose one box per word (spec 4.2). The owner corrects the boxes."""
from dataclasses import dataclass

import cv2
import numpy as np

from hw.notebook.page import RuledLines, _dark, _long_rows, is_ink

MIN_PART = 0.05  # parts smaller than this (in pitch, squared) are dust
# Measured on the owner's pages: gaps inside a word are 0-0.3 pitch, gaps between words 0.4-1.5.
WORD_GAP = 0.4  # a gap smaller than this (in pitch) joins two parts into one word
TALL = 0.9  # a part taller than this (in pitch) can join two text lines, so it is cut at the ruled lines
HANG = 0.8  # a piece below a cut, shorter than this and narrower than TAIL_W (in pitch),
TAIL_W = 0.5  # is a descender of the line above


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int


def ink_mask(image: np.ndarray, ruled: RuledLines) -> np.ndarray:
    """Blue ink pixels of a deskewed page as bool HxW.

    Ruled-line pixels are removed only in a thin band around each found line, so ink of any color
    stays. A stroke that crosses a line is filled back in where it has ink above and below the band.
    """
    # The owner writes only in blue ink, so black and grey (lines, margins, shadows) are never ink.
    ink = is_ink(image)
    band = max(3, int(round(0.06 * ruled.pitch)))
    rows = np.zeros(ink.shape, bool)
    for y in ruled.ys:
        rows[max(0, int(y) - band):int(y) + band + 1] = True
    # Widen a little, so the rounded line ends and soft line edges go too.
    lines = (cv2.dilate(_long_rows(_dark(image)), np.ones((3, 9), np.uint8)) > 127) & rows
    ink &= ~lines
    closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2 * band + 3, 1), np.uint8)) > 0
    ink |= closed & lines
    # Margin lines and page edges are long vertical runs, not handwriting.
    tall = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(2 * ruled.pitch), 1), np.uint8)) > 0
    return ink & ~tall


def _parts(ink: np.ndarray, ys: np.ndarray, pitch: float) -> list[tuple[list[int], int]]:
    """Connected ink parts as ([x0, y0, x1, y1], text line).

    A part taller than TALL pitch joins words on two lines (a "g" touching the word below).
    It is cut at the ruled lines. A piece that hangs just below a cut line is a descender,
    so it belongs to the text line above that ruled line.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    cut = ink.copy()
    cut_rows: list[int] = []
    for i, (x, y, w, h, _) in enumerate(stats[1:], start=1):
        if h > TALL * pitch:
            for ry in ys[(ys > y) & (ys < y + h)]:
                r = int(round(ry))
                cut[r - 1:r + 2, x:x + w] &= lab[r - 1:r + 2, x:x + w] != i
                cut_rows.append(r)
    n, _, stats, _ = cv2.connectedComponentsWithStats(cut.astype(np.uint8), connectivity=8)
    out = []
    for x, y, w, h, area in stats[1:]:
        if area < (MIN_PART * pitch) ** 2:
            continue
        # A descender tail is one narrow stroke; a word body that starts at the cut is wide.
        tail = h < HANG * pitch and w < TAIL_W * pitch
        hang = [r for r in cut_rows if r < y <= r + 3] if tail else []
        # Text sits above its ruled line, so a part belongs to the first line below its center.
        line = int(np.searchsorted(ys, hang[0])) if hang else int(np.searchsorted(ys, y + h / 2))
        out.append(([int(x), int(y), int(x + w), int(y + h)], line))
    return out


def propose_words(ink: np.ndarray, ruled: RuledLines) -> list[Box]:
    lines: dict[int, list] = {}
    for part, line in _parts(ink, np.asarray(ruled.ys), ruled.pitch):
        lines.setdefault(line, []).append(part)
    out = []
    for line in sorted(lines):
        words: list[list] = []
        for p in sorted(lines[line]):
            if words and p[0] - words[-1][2] < WORD_GAP * ruled.pitch:
                wd = words[-1]
                words[-1] = [min(wd[0], p[0]), min(wd[1], p[1]), max(wd[2], p[2]), max(wd[3], p[3])]
            else:
                words.append(p)
        out += [Box(int(a), int(b), int(c - a), int(d - b)) for a, b, c, d in words]
    return out
