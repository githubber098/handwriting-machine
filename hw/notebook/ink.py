"""Find the ink on a page and propose one box per word (spec 4.2). The owner corrects the boxes."""
from dataclasses import dataclass

import cv2
import numpy as np

from hw.notebook.page import RuledLines, _dark, _long_rows, blueness, normalized

MIN_PART = 0.05  # parts smaller than this (in pitch, squared) are dust
INK_DARK = 0.80  # ink is at least this much darker than the paper
INK_BLUE = 0.12  # ink is at least this much bluer than the paper
WORD_GAP = 0.25  # a gap smaller than this (in pitch) joins two parts into one word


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
    ink = (normalized(image) < INK_DARK) & (blueness(image) > INK_BLUE)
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


def propose_words(ink: np.ndarray, ruled: RuledLines) -> list[Box]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    ys = np.asarray(ruled.ys)
    lines: dict[int, list] = {}
    for x, y, w, h, area in stats[1:]:
        if area < (MIN_PART * ruled.pitch) ** 2:
            continue
        # Text sits above its ruled line, so a part belongs to the first line below its center.
        line = int(np.searchsorted(ys, y + h / 2))
        lines.setdefault(line, []).append([x, y, x + w, y + h])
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
