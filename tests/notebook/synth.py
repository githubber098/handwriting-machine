"""Draw synthetic notebook pages for tests. No owner images go into the tests."""
import cv2
import numpy as np

BLUE = (225, 175, 120)  # BGR of a light blue ruled line


def word(n_letters: int = 3, core: int = 24, asc: int = 0, desc: int = 0, thick: int = 4,
         slant: float = 0.0, letter_w: int = 14, letter_gap: int = 6) -> tuple[np.ndarray, int]:
    """A word of vertical strokes. Returns (bool ink image, baseline row).

    Each letter is two vertical strokes of height `core`. The first letter has an ascender of
    `asc` px, the last a descender of `desc` px. `slant` (degrees) leans the strokes right.
    """
    pad = thick + 2
    h = asc + core + desc + 2 * pad
    base = pad + asc + core
    shear = np.tan(np.radians(slant))
    w = n_letters * (letter_w + letter_gap) + int(h * abs(shear)) + 2 * pad
    img = np.zeros((h, w), np.uint8)
    for i in range(n_letters):
        x = pad + i * (letter_w + letter_gap)
        for sx in (x, x + letter_w):
            top = base - core - (asc if i == 0 and sx == x else 0)
            bot = base + (desc if i == n_letters - 1 and sx == x + letter_w else 0)
            dx = lambda y: int(round((base - y) * shear))
            cv2.line(img, (sx + dx(top), top), (sx + dx(bot), bot), 255, thick)
    return img > 0, base


def page(pitch: int = 60, n_lines: int = 8, words=(), angle: float = 0.0, width: int = 900,
         top: int = 80, x0: int = 30) -> np.ndarray:
    """A BGR page with ruled lines. `words` holds (line, x, ink, baseline_row, offset_px) tuples.

    The word's baseline sits at the ruled line y plus offset_px (positive is lower).
    """
    h = top + n_lines * pitch + 40
    img = np.full((h, width, 3), 255, np.uint8)
    for i in range(n_lines):
        y = top + i * pitch
        cv2.line(img, (x0, y), (width - x0, y), BLUE, 2)
    for line, x, ink, base, off in words:
        y = top + line * pitch + off - base
        region = img[y:y + ink.shape[0], x:x + ink.shape[1]]
        region[ink] = (30, 30, 30)
    if angle:
        m = cv2.getRotationMatrix2D((width / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (width, h), borderValue=(255, 255, 255))
    return img


def line_y(i: int, pitch: int = 60, top: int = 80) -> int:
    return top + i * pitch
