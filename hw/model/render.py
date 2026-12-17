"""Draw model A's words in the notebook style (spec 6.2, 6.3).

Owner decisions: the pen width is constant along a stroke (2026-11-25) and changes from stroke to stroke
(2026-11-26), sampled from the notebook thickness values; one width per word looked generated. Model A has no pressure or speed output.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PAPER = 255
LINE = (200, 200, 200)


# The owner chose the pen by eye: 0.385 mm (2026-11-25), then thinner (2026-12-03). Photo blur widens measured strokes.
PEN = 0.3 / 7.5  # pitch units: a 0.3 mm pen on the 7.5 mm line gap
TRIM = (5, 95)  # percentiles: outside them are wrong word boxes (gaps of -3 or 16 line gaps, a word a line off)


def _middle(values) -> np.ndarray:
    v = np.array(values, float)
    lo, hi = np.percentile(v, TRIM)
    return v[(v >= lo) & (v <= hi)]


def _text_starts(margins) -> np.ndarray:
    """Line starts right of the margin line. Lines that start left of it begin with a pointer ("->", "1."),
    which pages do not write (owner, 2026-11-26)."""
    m = _middle(margins)
    m = m[m >= 0]
    return m if len(m) else np.zeros(1)


class StyleError(ValueError):
    pass


@dataclass
class Style:
    thickness: np.ndarray        # notebook pen widths, pitch units
    gap: np.ndarray              # notebook word gaps, ink edge to ink edge, pitch units
    baseline_offset: np.ndarray  # notebook baseline offsets, pitch units, positive below the ruled line
    ink_bgr: tuple[float, float, float]
    ink_sd: float                # grey-level spread of the ink pixels, 0-255
    x_scale: float = 1.0
    shear_deg: float = 0.0
    left_margin: np.ndarray = field(default_factory=lambda: np.zeros(1))  # line start right of the margin line
    right_end: np.ndarray = field(default_factory=lambda: np.zeros(1))    # space left at a line break
    drift_slope: np.ndarray = field(default_factory=lambda: np.zeros(1))  # baseline change per pitch along a line
    strike_rate: float = 0.0                                              # struck words per word
    strike_shapes: dict = field(default_factory=dict)                     # counts of single, double, scribble


@dataclass
class Word:
    strokes: list[np.ndarray]  # pitch units, the ruled line at y = 0
    widths: list[float]        # pen width of each stroke, pitch units
    hit_limit: bool = False    # generation stopped at the step limit


def load_style(stats: Path, calibration: Path, script: str = "roman") -> Style:
    stats = Path(stats)
    data = json.loads(stats.read_text()) if stats.exists() else {}
    r = data.get(script)
    if not r and script != "roman":  # Hindi spec 5.2: the English values until the Hindi pages are labeled
        print(f"No {script} notebook stats yet: the English values are used.")
        r = data.get("roman")
    if not r or "ink_bgr" not in r or "right_end" not in r:
        raise StyleError("no Roman notebook stats with the ink color. Run: uv run python -m hw notebook stats")
    # One Kannada page of short answers measured no line ends or margins (2026-12-17): those come from English.
    r = {k: (v if v != [] else data.get("roman", {}).get(k, v)) for k, v in r.items()}
    cal = json.loads(Path(calibration).read_text()) if Path(calibration).exists() else {}
    widths = _middle(r["thickness"])
    # Word gaps are the full notebook gaps (owner, 2026-11-27); they were 60% before the blind test.
    offsets = _middle(r["baseline_offset"])
    if script == "devanagari":  # the middle half: the 5-95% range moved words a letter height off the line (2026-12-12)
        lo, hi = np.percentile(offsets, [25, 75])
        offsets = offsets[(offsets >= lo) & (offsets <= hi)]
    return Style(widths * PEN / np.median(widths), _middle(r["gap"]), offsets,
                 tuple(r["ink_bgr"]), float(r["ink_sd"]), cal.get("x_scale", 1.0), cal.get("shear_deg", 0.0),
                 _text_starts(r["left_margin"]), _middle(r["right_end"]),
                 _middle(r["drift_slope"]), float(r["strike_rate"]), dict(r["strike_shapes"]))


def _paint(img: np.ndarray, words: list[Word], style: Style, seed: int | None, x0: float, y0: float,
           pitch_px: int) -> np.ndarray:
    """img with the words drawn in the notebook ink color and grain; (x0, y0) is the pixel of the origin."""
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.uint8)
    for word in words:
        for s, width in zip(word.strokes, word.widths):
            pen = max(1, round(width * pitch_px) - 1)  # cv2 draws about one pixel wider than asked
            p = np.round(s * pitch_px + [x0, y0]).astype(np.int32)
            if len(p) == 1:
                cv2.circle(alpha, tuple(int(v) for v in p[0]), max(1, pen // 2), 255, -1, cv2.LINE_AA)
            else:
                cv2.polylines(alpha, [p], False, 255, pen, cv2.LINE_AA)
    grain = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, style.ink_sd, (h, w)).astype(np.float32), (0, 0), 1)
    ink = np.array(style.ink_bgr, np.float32) + grain[..., None]
    a = (alpha.astype(np.float32) / 255)[..., None]
    return np.clip(img * (1 - a) + ink * a, 0, 255).astype(np.uint8)


def render(words: list[Word], style: Style, seed: int | None, pitch_px: int = 156) -> np.ndarray:
    """BGR image: the words in the notebook ink color and grain, with the ruled line at y = 0."""
    pts = np.concatenate([s for w in words for s in w.strokes] + [np.zeros((1, 2))]) * pitch_px
    pad = pitch_px
    x0, y0 = pts.min(0) - pad
    w, h = (pts.max(0) - pts.min(0)).astype(int) + 2 * pad
    img = np.full((h, w, 3), PAPER, np.float32)
    cv2.line(img, (0, int(-y0)), (w, int(-y0)), LINE, 1)
    return _paint(img, words, style, seed, -x0, -y0, pitch_px)


def render_page(words: list[Word], style: Style, seed: int | None, pitch_px: int = 80) -> np.ndarray:
    """BGR notebook page: ruled lines, the margin line, and the words in page coordinates (hw.model.page)."""
    from hw.model.page import LINE_WIDTH, LINES, MARGIN, TOP
    h, w = int((TOP + LINES + 1) * pitch_px), int((MARGIN + LINE_WIDTH) * pitch_px)
    img = np.full((h, w, 3), PAPER, np.float32)
    for k in range(LINES):
        y = int((TOP + k) * pitch_px)
        cv2.line(img, (0, y), (w, y), LINE, 1)
    x = int(MARGIN * pitch_px)
    cv2.line(img, (x, 0), (x, h), LINE, 1)
    return _paint(img, words, style, seed, MARGIN * pitch_px, TOP * pitch_px, pitch_px)
