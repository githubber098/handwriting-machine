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


def normalized(image: np.ndarray) -> np.ndarray:
    """Gray brightness divided by the local paper brightness: paper is about 1.0.

    This removes shadows, warm light and paper color, so no rule depends on the ink or line color.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    k = max(15, min(gray.shape) // 40) | 1
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), (0, 0), k)
    return gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1)


def blueness(image: np.ndarray) -> np.ndarray:
    """Blue minus red, each divided by its local paper value: about 0 for paper, black and grey."""
    k = max(15, min(image.shape[:2]) // 40) | 1
    b, _, r = (image[:, :, i].astype(np.float32) for i in range(3))
    bg = lambda c: np.maximum(cv2.GaussianBlur(cv2.dilate(c, np.ones((k, k), np.uint8)), (0, 0), k), 1)
    return b / bg(b) - r / bg(r)


def has_color(image: np.ndarray) -> bool:
    """False for a grey scan, where blue ink cannot be told from black lines."""
    diff = np.abs(image[:, :, 0].astype(int) - image[:, :, 2].astype(int))
    return float(np.percentile(diff, 99.5)) > 15


def _dark(image: np.ndarray) -> np.ndarray:
    """Pixels darker than the paper as uint8 0/255, with small gaps in lines closed."""
    mask = (normalized(image) < LINE_DARK).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))


def _long_rows(mask: np.ndarray) -> np.ndarray:
    """Keep only long horizontal runs. Use it on a page that has no tilt."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, mask.shape[1] // 8), 1))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _long_cols(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, mask.shape[0] // 4)))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _rotate(image: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), borderValue=border)


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    return _rotate(image, -angle, (255, 255, 255))


def find_ruled_lines(image: np.ndarray, name: str) -> RuledLines:
    mask = _dark(image)
    w = image.shape[1]
    segs = cv2.HoughLinesP(mask, 1, np.pi / 1800, threshold=w // 8, minLineLength=w // 4, maxLineGap=20)
    if segs is None or not len(segs):
        raise PageError(f"{name}: no ruled lines found")
    # Image rows grow downward, so a counterclockwise turn gives a negative slope.
    angle = -float(np.median([np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in segs.reshape(-1, 4)]))
    flat = _long_rows(_rotate(mask, -angle, 0) if abs(angle) > 0.05 else mask) > 127
    rows = flat.sum(axis=1)
    on = rows > 0.3 * rows.max()
    ys, start = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            ys.append((start + y - 1) / 2)
            start = None
    if len(ys) < 3:
        raise PageError(f"{name}: no ruled lines found")
    ends = [np.flatnonzero(flat[int(round(y))]) for y in ys]
    ends = [e for e in ends if len(e)]
    x0, x1 = int(np.median([e[0] for e in ends])), int(np.median([e[-1] for e in ends]))
    # A long vertical line in the left part of the page is the margin line: words start after it.
    cols = np.flatnonzero((_long_cols(_rotate(mask, -angle, 0) if abs(angle) > 0.05 else mask) > 127).any(axis=0))
    cols = cols[cols < 0.4 * w]
    if len(cols):
        x0 = int(np.median(cols[cols >= cols.max() - 6]))  # the center of the right-most such line
    return RuledLines(ys, float(np.median(np.diff(ys))), angle, x0, x1)
