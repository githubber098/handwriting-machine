"""Load notebook page images, find the ruled lines, and correct the page tilt (spec 4.2)."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
import pypdfium2
from PIL import Image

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


def load_pages(path: Path) -> list[tuple[str, np.ndarray]]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pdf = pypdfium2.PdfDocument(str(path))
        return [(f"{path.stem}-p{i + 1}", _bgr(p.render(scale=PDF_DPI / 72).to_pil())) for i, p in enumerate(pdf)]
    if ext in IMAGE_TYPES:
        try:
            with Image.open(path) as img:
                return [(path.stem, _bgr(img))]
        except OSError as e:
            raise PageError(f"{path.name}: cannot read: {e}") from e
    raise PageError(f"{path.name}: unknown file type (use PDF, PNG, JPEG or HEIC)")


def _line_color(image: np.ndarray) -> np.ndarray:
    """Pixels with the ruled-line color, as uint8 0/255."""
    b, g, r = (image[:, :, i].astype(int) for i in range(3))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(int)
    if np.abs(b - r).max() < 10:  # a gray scan: ruled lines are the light-grey band
        mask = (gray > 130) & (gray < 235)
    else:  # ruled lines are blue; ink is dark grey or black
        mask = (b - r > 20) & (gray > 90)
    return mask.astype(np.uint8) * 255


def _long_rows(mask: np.ndarray) -> np.ndarray:
    """Keep only long horizontal runs. Use it on a page that has no tilt."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, mask.shape[1] // 8), 1))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _rotate(image: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), borderValue=border)


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    return _rotate(image, -angle, (255, 255, 255))


def find_ruled_lines(image: np.ndarray, name: str) -> RuledLines:
    mask = _line_color(image)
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
    return RuledLines(ys, float(np.median(np.diff(ys))), angle,
                      int(np.median([e[0] for e in ends])), int(np.median([e[-1] for e in ends])))
