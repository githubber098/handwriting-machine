"""Write a word with model A and draw its pen path (spec 6.1 A).

The drawing is plain: one blue thickness and no notebook adaptation. Plan 4 adds that (spec 6.2-6.3).
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from hw.model.data import encode
from hw.model.render import Style, Word
from hw.sessions import load_sessions

MAX_POINTS_PER_CHAR = 60
GAP_MM = 7.5  # the owner's notebook line gap
PEN_MM = 0.5  # the owner chose this: a 0.6 mm pen looked heavy
NEXT_WORD_GAP = 0.3  # pitch units: wider than a gap between letters, about one space
DOT = 0.02  # pitch units: the model's stray dots are 0-0.01, its short i-stems 0.03 or more
MARK = 0.1  # pitch units: a stroke smaller than this is a mark (a dot, or the model's short i-stem)
TRAIL = {"i": 2, "j": 1, "-": 1, ".": 1, ",": 1, "'": 1, '"': 2, ":": 2, ";": 2, "!": 2}  # marks a final character has
DOTS = {"i": 1, "j": 1, ".": 1, ",": 1, ";": 1, ":": 2, "!": 1, "?": 1, "'": 1, '"': 2, "%": 2}
INK = (140, 60, 30)  # BGR blue ballpoint, as in the notebook tests
LINE = (200, 200, 200)
# Common words for the check sheet. sheet_words() takes the first 20 that are in no owner prompt.
SHEET_WORDS = ("garden", "window", "yellow", "quickly", "brother", "market", "silver", "jumping", "frozen",
               "travel", "pocket", "ladder", "wizard", "honest", "bridge", "candle", "forest", "kitchen",
               "monkey", "puzzle", "velvet", "basket", "copper", "dinner", "engine", "flavor", "glitter",
               "harbor", "island", "jacket", "kettle", "lemon", "mirror", "napkin", "orange", "pepper")


class PieceError(RuntimeError):
    """A forced piece did not fit: no pen lift before it, or the attention did not move past it."""


FALLBACKS = [0]  # words written by model A alone after a PieceError


def _sample(o, bias: float, g) -> list[float]:
    pi = torch.softmax(o.pi_hat[0, 0].cpu() * (1 + bias), -1)
    j = int(torch.multinomial(pi, 1, generator=g))
    mx, my = o.mu_x[0, 0, j].item(), o.mu_y[0, 0, j].item()
    sx, sy = np.exp(o.log_sx[0, 0, j].item() - bias), np.exp(o.log_sy[0, 0, j].item() - bias)
    r = o.rho[0, 0, j].item()
    z1, z2 = torch.randn(2, generator=g).tolist()
    dx, dy = mx + sx * z1, my + sy * (r * z1 + np.sqrt(1 - r * r) * z2)
    end = float(torch.rand(1, generator=g).item() < o.e[0, 0].item())
    return [dx, dy, end]


@torch.no_grad()
def generate(net, norm: list[float], text: str, bias: float = 1.0, seed: int | None = None,
             pieces=()) -> np.ndarray:
    """(N, 3) offsets [dx, dy, end] in pitch units.

    Bias sampling as in Graves 2013, section 5.4: a higher bias gives a neater, less varied path.
    Generation stops when the attention window passes the last character, or at the step limit.

    pieces: (start, end, offsets) from hw.model.pieces.choose. A piece goes in when the attention reaches its
    first letter and the pen is lifted. Model A samples the move to it (the join), then the recorded rows go in
    as output and input. PieceError if no lift comes. After a piece, the attention moves to the next letter.
    """
    ids = torch.from_numpy(encode(text))[None]  # a bad character stops here, before any work
    device = next(net.parameters()).device
    ids = ids.to(device)
    mask = ids != 0
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    net.eval()
    queue = [(a, b, ((p[:, :2] - norm[:2]) / norm[2:]).tolist(), p[:, 2].tolist()) for a, b, p in pieces]
    x, state, out_pts, wait = torch.zeros(1, 3, device=device), None, [], 0
    limit = MAX_POINTS_PER_CHAR * len(text)
    while len(out_pts) < limit:
        o, state = net.step(x, state, ids, mask)
        if queue and int(o.phi[0, 0, :-1].argmax()) >= queue[0][0]:
            start, end, rows, ends = queue[0]
            if start == 0 or not out_pts or out_pts[-1][2] == 1:
                join = _sample(o, bias, g)
                join[2] = ends[0]
                for row in [join] + [[*r, e] for r, e in zip(rows[1:], ends[1:])]:
                    out_pts.append(row)
                    o, state = net.step(torch.tensor([row], dtype=torch.float32, device=device), state, ids, mask)
                # Read the letter after the piece; else model A writes the piece's last letter again.
                (h, c), kappa, *rest = state
                state = ((h, c), kappa.clamp(min=end + 1.0), *rest)  # places are 1-based
                queue.pop(0)
                wait = 0
            else:
                wait += 1
                if wait > 2 * MAX_POINTS_PER_CHAR:
                    raise PieceError(f"no pen lift before the piece {text[start:end]!r}")
        row = _sample(o, bias, g)
        out_pts.append(row)
        x = torch.tensor([row], dtype=torch.float32, device=device)
        phi = o.phi[0, 0]
        if phi[-1] > phi[:-1].max():
            break
    if queue:
        raise PieceError(f"the attention never reached the piece {text[queue[0][0]:queue[0][1]]!r}")
    off = np.array(out_pts, np.float32)
    off[:, :2] = off[:, :2] * norm[2:] + norm[:2]
    off[-1, 2] = 1
    return off


def drop_stray_dots(strokes: list[np.ndarray], word: str) -> list[np.ndarray]:
    """Remove dots the word's characters do not need.

    1. Keep only as many tiny dots as the word's i, j and punctuation have, the first ones drawn.
    2. Marks right of the last letter: keep only as many as the word's final i and punctuation have.
    3. Marks left of the first letter: the same rule for the word's first characters.
    """
    left = sum(DOTS.get(c, 0) for c in word)
    out = []
    for s in strokes:
        if np.ptp(s, 0).max() < DOT:
            if left == 0:
                continue
            left -= 1
        out.append(s)
    out = out or strokes  # a word made only of small strokes, such as "-"
    big = [s for s in out if np.ptp(s, 0).max() >= MARK]
    if not big:
        return out
    right = max(s[:, 0].max() for s in big)
    allow = 0
    for c in reversed(word):
        if c not in TRAIL:
            break
        allow += TRAIL[c]
    trailing = sorted((i for i, s in enumerate(out) if np.ptp(s, 0).max() < MARK and s[:, 0].min() > right),
                      key=lambda i: out[i][:, 0].min())
    drop = set(trailing[allow:])
    # 3. Marks left of the first letter: keep only as many as the word's first i, j and punctuation have.
    first = min(s[:, 0].min() for s in big)
    allow = 0
    for c in word:
        if c not in TRAIL:
            break
        allow += TRAIL[c]
    leading = sorted((i for i, s in enumerate(out) if np.ptp(s, 0).max() < MARK and s[:, 0].max() < first),
                     key=lambda i: -out[i][:, 0].max())
    drop |= set(leading[allow:])
    return [s for i, s in enumerate(out) if i not in drop]


def drop_next_word(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Cut at the first stroke that starts a word-sized gap right of the strokes before it.

    The space after each word lets the model start the next word; that start belongs to no letter here.
    """
    right = strokes[0][:, 0].max()
    for i, s in enumerate(strokes[1:], 1):
        if s[:, 0].min() > right + NEXT_WORD_GAP:
            return strokes[:i]
        right = max(right, s[:, 0].max())
    return strokes


def write_word(net, norm: list[float], word: str, bias: float = 1.0, seed: int | None = None,
               store: dict | None = None, rng=None) -> tuple[list[np.ndarray], bool]:
    """(strokes in pitch units, True if generation stopped at the step limit).

    A space follows the word: without it, generation stops while the pen still draws the last letter
    (an open o, a g without a tail).
    """
    from hw.model.strokes import from_offsets
    pieces = []
    if store:
        from hw.model.pieces import choose
        pieces = choose(word, store, rng)
    try:
        off = generate(net, norm, word + " ", bias, seed, pieces)
    except PieceError:  # model A writes the whole word, with the same seed
        FALLBACKS[0] += 1
        off = generate(net, norm, word + " ", bias, seed)
    return drop_stray_dots(drop_next_word(from_offsets(off)), word), len(off) >= MAX_POINTS_PER_CHAR * (len(word) + 1)


def make_word(net, norm: list[float], word: str, bias: float, seed: int | None, style: Style,
              rng: np.random.Generator, size: float = 1.0, store: dict | None = None) -> Word:
    """One word with its leftmost ink at x = 0 and its baseline at y = 0, in the calibrated size and slant.

    Each stroke gets its own pen width from the notebook values.
    """
    from hw.model.calibrate import shear, word_baseline
    strokes, hit = write_word(net, norm, word, bias, seed, store, rng)
    strokes = shear([s * style.x_scale * size for s in strokes], style.shear_deg)
    widths = [float(v) for v in rng.choice(style.thickness, len(strokes))]
    shift = np.array([-np.concatenate(strokes)[:, 0].min(), -word_baseline(strokes)])
    return Word([s + shift for s in strokes], widths, hit)


def write_line(net, norm: list[float], text: str, bias: float, seed: int | None, style: Style,
               store: dict | None = None) -> list[Word]:
    """Words in pitch units with the ruled line at y = 0. Each word is generated on its own: the model
    keeps its place in a single word, but it drops and adds letters in a long line.

    Size and slant come from the calibration; the pen width of each stroke, the gap and the baseline offset are notebook samples.
    """
    rng = np.random.default_rng(seed)
    words, right = [], 0.0
    for i, w in enumerate(text.split()):
        word = make_word(net, norm, w, bias, None if seed is None else seed * 1000 + i, style, rng, store=store)
        gap = float(rng.choice(style.gap)) + (np.mean(words[-1].widths) + np.mean(word.widths)) / 2 if words else 0.0  # ink edges
        offset = float(rng.choice(style.baseline_offset))
        shift = np.array([right + gap, offset])
        words.append(Word([s + shift for s in word.strokes], word.widths, word.hit_limit))
        right = np.concatenate(words[-1].strokes)[:, 0].max()
    return words


def draw(strokes: list[np.ndarray], pitch_px: int = 156, thick_px: int | None = None) -> np.ndarray:
    """BGR image: the path in blue on white, with the lowest 20% of the path on one grey ruled line.

    The default pen is PEN_MM wide on a GAP_MM line gap. Below about 10 px the pen width rounds badly.
    """
    thick_px = thick_px or round(pitch_px * PEN_MM / GAP_MM)
    pts = np.concatenate(strokes) * pitch_px
    pad = pitch_px
    x0, y0 = pts.min(0)
    base = np.percentile(pts[:, 1], 80)
    w = int(pts[:, 0].max() - x0) + 2 * pad
    h = int(pts[:, 1].max() - y0) + 2 * pad
    img = np.full((h, w, 3), 255, np.uint8)
    shift = np.array([pad - x0, pad - y0])
    cv2.line(img, (0, int(base + shift[1])), (w, int(base + shift[1])), LINE, 1)
    for s in strokes:
        p = np.round(s * pitch_px + shift).astype(np.int32)
        if len(p) == 1:
            cv2.circle(img, tuple(int(v) for v in p[0]), max(1, thick_px // 2), INK, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [p], False, INK, thick_px, cv2.LINE_AA)
    return img


def sheet_words(sessions: Path) -> list[str]:
    """20 check words that the owner never wrote, so the sheet shows new words."""
    seen = set()
    if Path(sessions).exists():
        seen = {w.lower() for s in load_sessions(sessions) for w in s.text.split()}
    return [w for w in SHEET_WORDS if w not in seen][:20]
