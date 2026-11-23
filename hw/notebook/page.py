"""Load notebook page images, find the ruled lines, and correct the page tilt (spec 4.2)."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pillow_heif
import pypdfium2
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".heic", ".heif", ".tif", ".tiff"}
PDF_DPI = 200


class PageError(ValueError):
    pass


@dataclass
class RuledLines:
    ys: list[float]  # pixel rows of the lines, top to bottom
    pitch: float
    angle: float  # degrees; the page is turned this much counterclockwise
    x0: int  # left end of the lines
    x1: int  # right end of the lines


def _bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def load_pages(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Yield one (name, BGR page) at a time, so a long PDF does not fill the memory."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pdf = pypdfium2.PdfDocument(str(path))
        try:
            for i in range(len(pdf)):
                yield f"{path.stem}-p{i + 1}", _bgr(pdf[i].render(scale=PDF_DPI / 72).to_pil())
        finally:
            pdf.close()
        return
    if ext not in IMAGE_TYPES:
        raise PageError(f"{path.name}: unknown file type (use PDF, PNG, JPEG or HEIC)")
    try:
        with Image.open(path) as img:
            page = _bgr(ImageOps.exif_transpose(img))  # phone photos store the turn in EXIF
    except OSError as e:
        raise PageError(f"{path.name}: cannot read: {e}") from e
    yield path.stem, page


LINE_DARK = 0.92  # a pixel this much darker than the paper can be part of a ruled line
N_STRIPS = 10  # the page is cut into this many vertical strips to follow curved ruled lines


def _paper_level(channel: np.ndarray) -> np.ndarray:
    """The local paper value of one uint8 channel: a large median, so ink, lines and glare do not move it."""
    h, w = channel.shape
    small = cv2.resize(channel, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    k = 2 * (max(15, min(small.shape) // 6) // 2) + 1
    return np.maximum(cv2.resize(cv2.medianBlur(small, k), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32), 1)


def normalized(image: np.ndarray) -> np.ndarray:
    """Gray brightness divided by the local paper brightness: paper is about 1.0.

    This removes shadows, warm light and paper color, so no rule depends on the light.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / _paper_level(gray)


def hue_sat(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hue (OpenCV 0-180) and saturation (0-1) after a white balance against the local paper color."""
    wb = np.stack([np.clip(image[:, :, c].astype(np.float32) / _paper_level(image[:, :, c]), 0, 1)
                   for c in range(3)], axis=2)
    hsv = cv2.cvtColor((wb * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    return hsv[:, :, 0], hsv[:, :, 1] / 255.0


def is_ink(image: np.ndarray) -> np.ndarray:
    """Blue ink: darker than the paper, with a blue hue and real color.

    The owner writes only in blue. Grey or black lines, red ticks and shadows have no blue color.
    Measured on the owner's photos: ink hue about 117, saturation 0.2-0.3; grey lines below 0.1.
    """
    hue, sat = hue_sat(image)
    return (normalized(image) < 0.85) & (hue >= 95) & (hue <= 140) & (sat > 0.10)


def paper(image: np.ndarray) -> np.ndarray:
    """Everything except a strongly orange-brown background (a wooden desk), and not near its edge."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    desk = ((hsv[:, :, 0] <= 25) & (hsv[:, :, 1] > 70)).astype(np.uint8)
    desk = cv2.morphologyEx(desk, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return cv2.dilate(desk, np.ones((15, 15), np.uint8)) == 0


def has_color(image: np.ndarray) -> bool:
    """False for a grey scan, where blue ink cannot be told from black lines."""
    diff = np.abs(image[:, :, 0].astype(int) - image[:, :, 2].astype(int))
    return float(np.percentile(diff, 99.5)) > 15


def _dark(image: np.ndarray) -> np.ndarray:
    """Pixels darker than the paper as uint8 0/255, with small gaps in lines closed."""
    mask = ((normalized(image) < LINE_DARK) & paper(image)).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))


def _long_rows(mask: np.ndarray, length: int | None = None) -> np.ndarray:
    """Keep only horizontal runs of at least `length` px (default: 1/8 of the width)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length or max(3, mask.shape[1] // 8), 1))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _rotate(image: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), borderValue=border)


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    return _rotate(image, -angle, (255, 255, 255))


def _pitch(profile: np.ndarray) -> int:
    """Line spacing from the autocorrelation of the row profile."""
    p = profile - profile.mean()
    ac = np.correlate(p, p, "full")[len(p) - 1:]
    lo, hi = 12, max(13, len(p) // 6)
    return lo + int(np.argmax(ac[lo:hi]))


def _peaks(profile: np.ndarray, pitch: int) -> list[int]:
    """Rows that are the strongest within 0.35 pitch, and at least 30% of the strongest line nearby."""
    p = cv2.GaussianBlur(profile.astype(np.float32).reshape(-1, 1), (1, 0), 1.5).ravel()
    r = max(2, int(pitch * 0.35))
    local = cv2.dilate(p.reshape(-1, 1), np.ones((max(3, pitch * 6) | 1, 1), np.float32)).ravel()
    out: list[int] = []
    for y in range(len(p)):
        if p[y] > 0.3 * local[y] and p[y] > 2 and p[y] == p[max(0, y - r):y + r + 1].max():
            if not out or y - out[-1] > r:
                out.append(y)
    return out


def trace_lines(image: np.ndarray, name: str) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    """Follow each ruled line across the page (see _trace). Blue ink is left out first, because
    dense ink on a grey ruled line hides it. Notebooks with blue ruled lines need the blue pixels,
    so the second try keeps them."""
    dark = _dark(image)
    try:
        ink = cv2.dilate(is_ink(image).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return _trace(np.where(ink, 0, dark).astype(np.uint8), image.shape[1], name)
    except PageError:
        return _trace(dark, image.shape[1], name)


def _trace(dark: np.ndarray, width: int, name: str) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    """Follow each ruled line across the page, also when the photo bends it.

    Returns one polynomial y(x) per line (top to bottom), the pitch, and the x range of the lines.
    The page is cut into vertical strips. In each strip the ruled lines are row-profile peaks.
    Peaks are joined from strip to strip, each line gets a curve fit, wrong joins are dropped,
    and gaps of k spacings get k - 1 lines, because ruled lines are evenly spaced.
    """
    mask = _long_rows(dark, max(15, width // 40)) > 127
    cols = np.flatnonzero(mask.sum(axis=0) > 2)
    if len(cols) < 2:
        raise PageError(f"{name}: no ruled lines found")
    x0, x1 = int(cols[0]), int(cols[-1])
    edges = np.linspace(x0, x1, N_STRIPS + 1).astype(int)
    centers = (edges[:-1] + edges[1:]) / 2
    profiles = [mask[:, a:b].sum(axis=1).astype(np.float32) for a, b in zip(edges, edges[1:])]
    pitch = _pitch(np.sum(profiles, axis=0))
    pk = [_peaks(p, pitch) for p in profiles]
    candidates = []
    for start, y in [(i, y) for i in range(N_STRIPS) for y in pk[i]]:
        ys = {start: float(y)}
        for step in (1, -1):
            prev, slope, i = float(y), 0.0, start + step
            while 0 <= i < N_STRIPS:
                near = [q for q in pk[i] if abs(q - (prev + slope)) < 0.35 * pitch]
                if near:
                    q = min(near, key=lambda q: abs(q - (prev + slope)))
                    slope, prev = q - prev, float(q)
                    ys[i] = prev
                else:
                    prev += slope
                i += step
        if len(ys) >= 0.6 * N_STRIPS:
            xs = np.array([centers[i] for i in sorted(ys)])
            yv = np.array([ys[i] for i in sorted(ys)])
            deg = 2 if len(xs) >= 6 else 1
            c = np.polyfit(xs, yv, deg)
            ok = np.abs(np.polyval(c, xs) - yv) < 0.2 * pitch  # drop the points of a wrong join
            if ok.sum() >= 0.6 * N_STRIPS:
                candidates.append((int(ok.sum()), np.polyfit(xs[ok], yv[ok], deg)))
    grid = np.linspace(x0, x1, 20)
    kept: list[np.ndarray] = []
    for _, c in sorted(candidates, key=lambda t: -t[0]):  # the best-supported lines first
        if all(np.abs(np.polyval(c, grid) - np.polyval(k, grid)).min() > 0.5 * pitch for k in kept):
            kept.append(c)
    kept.sort(key=lambda c: float(np.polyval(c, (x0 + x1) / 2)))
    lines: list[np.ndarray] = []
    for a, b in zip(kept, kept[1:] + [None]):
        lines.append(a)
        if b is not None:
            if len(a) != len(b):
                a, b = np.polyfit(grid, np.polyval(a, grid), 2), np.polyfit(grid, np.polyval(b, grid), 2)
            gap = np.polyval(b, grid) - np.polyval(a, grid)
            k = int(round(float(np.median(gap)) / pitch))
            # 80% of the width is enough: the page edges of a photo bend a little.
            if k >= 2 and np.mean(np.abs(gap / k - pitch) < 0.25 * pitch) >= 0.8:
                lines += [a + (b - a) * j / k for j in range(1, k)]
    if len(lines) < 3:
        raise PageError(f"{name}: no ruled lines found")
    return lines, float(pitch), (x0, x1)


def flatten(image: np.ndarray, name: str) -> np.ndarray:
    """Bend the page so that every ruled line is straight and horizontal (photos curl and tilt)."""
    lines, _, (x0, x1) = trace_lines(image, name)
    h, w = image.shape[:2]
    xmid = (x0 + x1) / 2
    target = np.array([np.polyval(c, xmid) for c in lines])
    rows = np.arange(h, dtype=np.float32)
    map_y = np.empty((h, w), np.float32)
    for x in range(w):
        source = np.array([np.polyval(c, x) for c in lines])
        map_y[:, x] = rows + np.interp(rows, target, source - target)
    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def find_ruled_lines(image: np.ndarray, name: str) -> RuledLines:
    lines, pitch, (x0, x1) = trace_lines(image, name)
    xmid = (x0 + x1) / 2
    ys = [float(np.polyval(c, xmid)) for c in lines]
    slope = float(np.median([np.polyval(np.polyder(c), xmid) for c in lines]))
    angle = -float(np.degrees(np.arctan(slope)))  # rows grow downward, so a counterclockwise turn has a negative slope
    x0 = _margin(image, float(pitch), x0, x1) or x0
    return RuledLines(ys, float(np.median(np.diff(ys))), angle, int(x0), int(x1))


def _margin(image: np.ndarray, pitch: float, x0: int, x1: int) -> int | None:
    """x of the margin line at mid-height, or None. Words start after it.

    The margin is a long, near-vertical dark line in the left 40% of the page. A photo can
    lean it a few degrees, so the dark pixels are counted along slanted columns too.
    """
    h, w = image.shape[:2]
    m = cv2.morphologyEx(_dark(image), cv2.MORPH_OPEN, np.ones((int(1.5 * pitch), 1), np.uint8)) > 127
    m[:, int(x0 + 0.4 * (x1 - x0)):] = False
    yy, xx = np.nonzero(m)
    if not len(xx):
        return None
    score = np.zeros(3 * w)
    for a in np.arange(-4, 4.01, 0.25):  # degrees
        pos = np.round(xx - (yy - h / 2) * np.tan(np.radians(a))).astype(int) + w
        # Dark pixels in a 7 px band per page height: about 1 per px of line width for a full line.
        band = np.convolve(np.bincount(pos, minlength=3 * w), np.ones(7), "same") / h
        score = np.maximum(score, band)
    score = score[w:2 * w]
    # Lines near the photo edge are the page edge, not a margin.
    peaks = [x for x in range(max(int(pitch), x0), w - 3) if score[x] >= 0.4 and score[x] == score[x - 3:x + 4].max()]
    if not peaks:
        return None
    strong = [x for x in peaks if score[x] >= 0.5 * max(score[x] for x in peaks)]
    # shortcut: one x at mid-height; a leaning margin moves by up to about 0.5 pitch at the top and bottom.
    return strong[-1]  # the right-most line of a double margin
