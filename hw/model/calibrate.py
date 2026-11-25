"""Match model A's letter size and slant to the notebook (spec 6.3).

Model words are measured with the notebook measure functions, so both sides use the same ruler.
"""
import cv2
import numpy as np

from hw.notebook.measure import baseline_row, slant, x_height

PEN = 0.07  # pitch units: about the notebook median pen width
SCALE_LIMITS = (0.5, 2.0)
SHEAR_LIMIT = 20.0  # degrees
MIN_WORDS = 10


def shear(strokes: list[np.ndarray], degrees: float) -> list[np.ndarray]:
    """Positive leans right. y points down, so a point above y = 0 moves right."""
    t = np.tan(np.radians(degrees))
    return [s - np.column_stack([s[:, 1] * t, np.zeros(len(s))]) for s in strokes]


def _mask(strokes: list[np.ndarray], pitch_px: int) -> tuple[np.ndarray, float]:
    """(bool ink mask of the word, the y in pitch units of the mask's top row)."""
    pts = np.concatenate(strokes) * pitch_px
    pad = pitch_px // 2
    x0, y0 = pts.min(0) - pad
    w, h = (pts.max(0) - pts.min(0)).astype(int) + 2 * pad
    mask = np.zeros((h, w), np.uint8)
    pen = max(1, round(PEN * pitch_px) - 1)  # cv2 draws about one pixel wider than asked
    for s in strokes:
        p = np.round(s * pitch_px - [x0, y0]).astype(np.int32)
        cv2.polylines(mask, [p], False, 1, pen)
        if len(p) == 1:
            cv2.circle(mask, tuple(int(v) for v in p[0]), max(1, pen // 2), 1, -1)
    return mask.astype(bool), y0 / pitch_px


def measure_word(strokes: list[np.ndarray], pitch_px: int = 60) -> tuple[float, float]:
    """(x-height in pitch units, slant in degrees) of the word drawn as a bool ink mask."""
    ink, _ = _mask(strokes, pitch_px)
    return x_height(ink, pitch_px), slant(ink)


def word_baseline(strokes: list[np.ndarray], pitch_px: int = 60) -> float:
    """y in pitch units of the bottom of the x-height band, as the notebook stats measure it.

    Descenders (g, p, y) fall below it, so they do not lift the word.
    """
    ink, top = _mask(strokes, pitch_px)
    return top + baseline_row(ink) / pitch_px


def calibrate(measured: list[tuple[float, float]], target: dict) -> dict:
    """{"x_scale", "shear_deg"} that move the measured medians onto the notebook medians."""
    good = [(h, s) for h, s in measured if np.isfinite(h) and h > 0]
    if len(good) < MIN_WORDS:
        raise ValueError(f"only {len(good)} words could be measured: fewer than {MIN_WORDS}")
    h, s = np.median(good, axis=0)
    scale = float(np.median(target["x_height"]) / h)
    angle = float(np.median(target["slant"]) - s)
    clamped = {"x_scale": float(np.clip(scale, *SCALE_LIMITS)),
               "shear_deg": float(np.clip(angle, -SHEAR_LIMIT, SHEAR_LIMIT))}
    if clamped != {"x_scale": scale, "shear_deg": angle}:
        print(f"Warning: calibration {scale:.2f}x, {angle:.1f} degrees is outside the limits; clamped.")
    return clamped
