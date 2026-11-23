"""Draw synthetic notebook pages for tests. No owner images go into the tests."""
import cv2
import numpy as np

BLUE = (225, 175, 120)  # BGR of a light blue ruled line
INK = (140, 60, 30)  # BGR of blue ballpoint ink: the owner writes only in blue


def word(n_letters: int = 3, core: int = 24, asc: int = 0, desc: int = 0, thick: int = 4,
         slant: float = 0.0, letter_w: int = 14, letter_gap: int = 6, joiner: bool = False) -> tuple[np.ndarray, int]:
    """A word of vertical strokes. Returns (bool ink image, baseline row).

    Each letter is two vertical strokes of height `core`. The first letter has an ascender of
    `asc` px, the last a descender of `desc` px. `slant` (degrees) leans the strokes right.
    `joiner` adds a cursive joining stroke along the baseline.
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
    if joiner:
        cv2.line(img, (pad, base), (pad + n_letters * (letter_w + letter_gap) - letter_gap, base), 255, thick)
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
        region[ink] = INK
    if angle:
        m = cv2.getRotationMatrix2D((width / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (width, h), borderValue=(255, 255, 255))
    return img


def line_y(i: int, pitch: int = 60, top: int = 80) -> int:
    return top + i * pitch


def realistic(line_color=None, ink=INK, margin=False, gray=False, noise=0.0, dotted=False, lean=0.0):
    """A page closer to a real scan: anti-aliased text, other line and ink colors, noise.

    Returns (BGR page, bool truth mask of the ink). It has 6 text lines of 4 words each.
    """
    img = page(words=())
    if line_color is not None:
        img[np.all(img != 255, axis=2)] = line_color
    if dotted:
        img[:, ::7] = 255  # a gap in every ruled line each 7 px
    if margin:
        d = int(round(np.tan(np.radians(lean)) * img.shape[0] / 2))  # a photo can lean the line; x is 80 at mid-height
        cv2.line(img, (80 - d, 0), (80 + d, img.shape[0]), (60, 60, 210), 2)  # red margin line
    t = np.zeros(img.shape[:2], np.uint8)
    for line in range(1, 7):
        for k in range(4):
            cv2.putText(t, "word", (100 + k * 190, 80 + line * 60 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 3, cv2.LINE_AA)
    a = t.astype(float)[..., None] / 255
    out = img * (1 - a) + np.array(ink) * a
    if noise:
        out = out + np.random.default_rng(0).normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if gray:
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return out, t > 127


def curl(img: np.ndarray, amp: float = 15.0) -> np.ndarray:
    """Bend the page like a photo of a curled notebook: rows move down by up to `amp` px in the middle."""
    h, w = img.shape[:2]
    xs = np.arange(w, dtype=np.float32)
    map_x = np.tile(xs, (h, 1))
    map_y = np.arange(h, dtype=np.float32)[:, None] - amp * np.sin(np.pi * xs / w)[None, :]
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def on_desk(img: np.ndarray, border: int = 60) -> np.ndarray:
    """Put the page on a brown wooden desk with dark grain lines, like a phone photo."""
    h, w = img.shape[:2]
    out = np.zeros((h + 2 * border, w + 2 * border, 3), np.uint8)
    out[:] = (40, 80, 140)  # BGR brown
    for y in range(0, out.shape[0], 9):
        cv2.line(out, (0, y), (out.shape[1], y + 4), (25, 50, 95), 2)  # grain
    out[border:border + h, border:border + w] = img
    return out
