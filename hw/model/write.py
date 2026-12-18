"""Write a word with model A and draw its pen path (spec 6.1 A).

The drawing is plain: one blue thickness and no notebook adaptation. Plan 4 adds that (spec 6.2-6.3).
"""
import functools
import unicodedata
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import torch

from hw.model.data import encode, spans
from hw.model.render import Style, Word
from hw.sessions import load_sessions

MAX_POINTS_PER_CHAR = 60
GAP_MM = 7.5  # the owner's notebook line gap
PEN_MM = 0.3  # the owner chose this: 0.6 and then 0.5 mm looked heavy
SLANT_SD = 3.0  # degrees per word: the notebook slant spread is 4.8, model A's own is 3.7 (2026-11-27)
NEXT_WORD_GAP = 0.3  # pitch units: wider than a gap between letters, about one space
DOT = 0.02  # pitch units: the model's stray dots are 0-0.01, its short i-stems 0.03 or more
MARK = 0.1  # pitch units: a stroke smaller than this is a mark (a dot, or the model's short i-stem)
TRAIL = {"i": 2, "j": 1, "-": 1, ".": 1, ",": 1, "'": 1, '"': 2, ":": 2, ";": 2, "!": 2}  # marks a final character has
DOTS = {"i": 1, "j": 1, ".": 1, ",": 1, ";": 1, ":": 2, "!": 1, "?": 1, "'": 1, '"': 2, "%": 2}
DOTS_DEVA = {"ं": 1, "ँ": 1, "़": 1, "ः": 2, ".": 1, ",": 1, "?": 1, "!": 1, ":": 2}
TRAIL_DEVA = {"ः": 2, ".": 1, ",": 1, "!": 2, "-": 1}
DOTS_KAN = {"ಂ": 1, "ಃ": 2, "ಥ": 1, "ಠ": 1, ".": 1, ",": 1, "?": 1, "!": 1, ":": 2}  # ಥ and ಠ have a dot inside
TRAIL_KAN = {"ಃ": 2, ".": 1, ",": 1, "!": 2, "-": 1}
HEAD_FLAT = 0.35  # a headline piece is at most this high for its width
HEAD_MIN = 0.1  # pitch units: a headline piece is at least this wide (letters are about 0.25 high)
HEAD_OVER = 0.05  # pitch units: a headline may stick out this far past the letters
ABOVE_DEVA = {"े": 1, "ै": 2, "ो": 1, "ौ": 2, "ि": 1, "ी": 1, "ं": 1, "ँ": 1, "ॅ": 1, "ॉ": 1}  # marks over the headline
POKE = 0.04  # pitch units: a stroke that rises this far over the headline is a mark over it
BREAK_DEVA = set("थधभशषझ")  # the owner's headline breaks over these: from 798 of their words; not अ, आ (owner, 2026-12-11)
HEAD_TILT = 0.5  # share of the owner's headline slope: the full slope over level letters looked random (2026-12-12)
HEAD_DEPTH = 0.3  # pitch units: headline to baseline, the median of model H's Hindi words (2026-12-12)
HEAD_BAND = 0.08  # pitch units: a flat piece this near the headline height is part of the headline
LA_REACH = 0.27  # the humps of a word-start ल reach this share of the way up to the headline: 95% of the owner's do (2026-12-12)
STEM = 0.06  # pitch units: over a break letter, the headline still covers its right stem this wide
# Upright stems per character in the owner's hand: a least-squares fit of the stems found in 1,000 of their words.
# The count is noisy (95% of words within 1), so only a miss by more than STEM_SLACK is a fault (2026-12-11).
STEM_WEIGHTS = {"ँ": -1.17, "ं": -0.06, "अ": 0.81, "आ": 2.04, "इ": 0.3, "ई": 0.11, "उ": -0.02, "ए": 0.93, "ऐ": 0.1, "ओ": 2.43, "क": 1.1, "ख": 1.51, "ग": 1.61, "घ": 1.18, "च": 1.01, "छ": 0.52, "ज": 1.08, "झ": 1.14, "ट": -0.05, "ठ": 0.73, "ड": 0.03, "ण": 0.94, "त": 0.89, "थ": 1.09, "द": -0.16, "ध": 0.87, "न": 1.06, "प": 1.06, "फ": 1.61, "ब": 1.16, "भ": 2.11, "म": 1.55, "य": 1.44, "र": 0.35, "ल": 1.06, "व": 1.12, "श": 1.34, "ष": 0.53, "स": 1.16, "ह": 0.07, "़": -0.16, "ा": 0.94, "ि": 0.88, "ी": 0.77, "ु": -1.45, "ू": -1.18, "ृ": -0.41, "े": 0.01, "ै": -0.68, "ो": 0.92, "ौ": 0.89, "्": -0.64}
STEM_SLACK = 1.2  # flags 9.5% of the owner's own words
HEAD_COVER = 0.75  # the headline covers at least this share of the letters' width; the owner rejects less (2026-12-06)
SPELL_TRIES = 4  # model H writes a word again this many times at most if a character is skipped or repeated
# Model H writes a word again until Apple Vision reads it exactly, at most this many times. 2026-12-05: OCR reads
# 62% of the owner's real words and 20% of single model H samples; with 24 tries 79% of words pass (8.6 tries mean).
OCR_TRIES = 24
SHAPE_TRIES = 8  # model K writes a word again this many times at most until its shape passes the kshape check


@functools.lru_cache(maxsize=1)
def kannada_shape() -> tuple[float, tuple[Path, ...]]:
    """(shape limit, fonts) for the model K try check: the limit is the owner's 80th percentile (kshape.limit)."""
    from hw.model import kshape
    from hw.model.data import owner_items
    from hw.model.strokes import from_offsets
    root = Path(__file__).resolve().parents[2] / "data"
    fonts = tuple(sorted((root / "fonts/kannada").glob("*.ttf")))
    own = owner_items(root / "sessions", "kannada") if (root / "sessions").exists() else []
    own = [(from_offsets(i.offsets), i.text) for i in own if " " not in i.text.strip()]
    if not fonts or not own:
        return float("inf"), ()
    return kshape.limit(own, list(fonts)), fonts
# Everyday Hindi check words (2 to 4 aksharas, no names), from the 300 most common in the Hindi corpus.
SHEET_WORDS_DEVA = ("समय", "काम", "बहुत", "कुछ", "लेकिन", "दोनों", "दुनिया", "परिवार", "शिक्षा", "परीक्षा",
                    "शब्द", "साल", "व्यक्ति", "सभी", "शहर", "तरह", "कारण", "प्रसिद्ध", "महिला", "नदी", "विकास",
                    "दौरान", "विशेष", "सेवा", "स्थान", "संगीत", "सामाजिक", "अनुसार", "लोगों", "कार्य", "प्राचीन",
                    "आगे", "इसलिए", "फिर", "उपलब्ध", "आधुनिक")
# Everyday Kannada check words (2 to 4 aksharas, with ottu, arkavattu and vowel signs), from the common corpus words.
SHEET_WORDS_KAN = ("ಮನೆ", "ನೀರು", "ಹಣ್ಣು", "ಬೆಟ್ಟ", "ಅಕ್ಕ", "ಮಕ್ಕಳು", "ಸಮಯ", "ಕೆಲಸ", "ಹಳ್ಳಿ", "ಪುಸ್ತಕ", "ಶಾಲೆ",
                   "ಊರು", "ದೊಡ್ಡ", "ಚಿಕ್ಕ", "ಕನ್ನಡ", "ಧರ್ಮ", "ಸೂರ್ಯ", "ಕಾರ್ಯ", "ಹೊಸ", "ಬೇಗ", "ಗಿಡ", "ನದಿ", "ರಾಜ್ಯ",
                   "ಸ್ನೇಹ", "ಹಬ್ಬ", "ಬಣ್ಣ", "ಊಟ", "ಹಾಡು", "ಕಥೆ", "ಮೊದಲು", "ಹೆಸರು", "ಬೆಳಕು", "ವಿದ್ಯೆ", "ಪ್ರೀತಿ")
INK = (140, 60, 30)  # BGR blue ballpoint, as in the notebook tests
LINE = (200, 200, 200)
# Common words for the check sheet. sheet_words() takes the first 20 that are in no owner prompt.
SHEET_WORDS = ("garden", "window", "yellow", "quickly", "brother", "market", "silver", "jumping", "frozen",
               "travel", "pocket", "ladder", "wizard", "honest", "bridge", "candle", "forest", "kitchen",
               "monkey", "puzzle", "velvet", "basket", "copper", "dinner", "engine", "flavor", "glitter",
               "harbor", "island", "jacket", "kettle", "lemon", "mirror", "napkin", "orange", "pepper")


@torch.no_grad()
def generate(net, norm: list[float], text: str, bias: float = 1.0, seed: int | None = None,
             trace: list[int] | None = None) -> np.ndarray:
    """(N, 3) offsets [dx, dy, end] in pitch units.

    Bias sampling as in Graves 2013, section 5.4: a higher bias gives a neater, less varied path.
    Generation stops when the attention window passes the last character, or at the step limit.
    trace gets the character the attention is on at each step (the spelling check uses it).
    """
    script, joined, i_order = getattr(net, "script", "roman"), getattr(net, "joined", True), getattr(net, "i_order", "")
    ids = torch.from_numpy(encode(text, script, joined, i_order))[None]  # a bad character stops here, before any work
    device = next(net.parameters()).device
    ids = ids.to(device)
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    net.eval()
    x, state, out_pts = torch.zeros(1, 3, device=device), None, []
    for _ in range(MAX_POINTS_PER_CHAR * len(text)):
        o, state = net.step(x, state, ids, ids != 0)
        pi = torch.softmax(o.pi_hat[0, 0].cpu() * (1 + bias), -1)
        j = int(torch.multinomial(pi, 1, generator=g))
        mx, my = o.mu_x[0, 0, j].item(), o.mu_y[0, 0, j].item()
        sx, sy = np.exp(o.log_sx[0, 0, j].item() - bias), np.exp(o.log_sy[0, 0, j].item() - bias)
        r = o.rho[0, 0, j].item()
        z1, z2 = torch.randn(2, generator=g).tolist()
        dx, dy = mx + sx * z1, my + sy * (r * z1 + np.sqrt(1 - r * r) * z2)
        end = float(torch.rand(1, generator=g).item() < o.e[0, 0].item())
        out_pts.append([dx, dy, end])
        x = torch.tensor([[dx, dy, end]], dtype=torch.float32, device=device)
        phi = o.phi[0, 0]
        if trace is not None:
            trace.append(int(phi[:-1].argmax()))
        if phi[-1] > phi[:-1].max():
            break
    if trace is not None and script != "kannada":  # token places to character places (model K keeps token places: its tokens are in drawing order): a joined letter's steps go over its characters in turn
        sp, t = spans(text, script, joined, i_order), trace[:]
        trace.clear()
        for j, run in groupby(t):
            r, (_, a, b) = len(list(run)), sp[min(j, len(sp) - 1)]
            trace += [a + q * (b - a) // max(r, b - a) for q in range(max(r, b - a))]
    off = np.array(out_pts, np.float32)
    off[:, :2] = off[:, :2] * norm[2:] + norm[:2]
    off[-1, 2] = 1
    return off


def drop_stray_dots(strokes: list[np.ndarray], word: str, script: str = "roman") -> list[np.ndarray]:
    """Remove dots the word's characters do not need.

    1. Keep only as many tiny dots as the word's i, j and punctuation have, the first ones drawn.
    2. Marks right of the last letter: keep only as many as the word's final i and punctuation have.
    3. Marks left of the first letter: the same rule for the word's first characters.
    """
    dots, trail = {"devanagari": (DOTS_DEVA, TRAIL_DEVA), "kannada": (DOTS_KAN, TRAIL_KAN)}.get(script, (DOTS, TRAIL))
    left = sum(dots.get(c, 0) for c in word)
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
        if c not in trail:
            break
        allow += trail[c]
    trailing = sorted((i for i, s in enumerate(out) if np.ptp(s, 0).max() < MARK and s[:, 0].min() > right),
                      key=lambda i: out[i][:, 0].min())
    drop = set(trailing[allow:])
    # 3. Marks left of the first letter: keep only as many as the word's first i, j and punctuation have.
    first = min(s[:, 0].min() for s in big)
    allow = 0
    for c in word:
        if c not in trail:
            break
        allow += trail[c]
    leading = sorted((i for i, s in enumerate(out) if np.ptp(s, 0).max() < MARK and s[:, 0].max() < first),
                     key=lambda i: -out[i][:, 0].max())
    drop |= set(leading[allow:])
    return [s for i, s in enumerate(out) if i not in drop]


def fit_headline(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Remove the headline pieces that model H puts left of the letters, and close the headline over the first letter.

    Model H draws the headline in pieces after the letters, and a later piece often lands left of the first
    letter: a loose dash that OCR reads as a letter (2026-12-06: 13 of 40 words). Each flat piece is cut at the
    first letter. The headline piece nearest in height then gets a straight part to the first letter, because the
    loose piece was the headline of that letter. With no headline left, the loose piece moves over the letters.
    """
    flat = [_flat(s) for s in strokes]
    letters = [s for s, f in zip(strokes, flat) if not f and np.ptp(s[:, 1]) >= MARK]  # a tick or a dash is no letter
    if not letters:
        return strokes
    # A flat stroke low in the word is a letter part, not a headline piece: the hump of the owner's ल. Cut as a
    # loose headline piece, it left a word-first ल as a lone stem (owner, sheet_joined9, 2026-12-12).
    top = float(np.median([s[:, 1].min() for s in letters]))
    flat = [f and abs(s[:, 1].mean() - top) <= HEAD_BAND for s, f in zip(strokes, flat)]
    letters += [s for s, f in zip(strokes, flat) if _flat(s) and not f]
    x0, x1 = min(s[:, 0].min() for s in letters), max(s[:, 0].max() for s in letters)
    out, heads, loose = [], [], []
    for s, f in zip(strokes, flat):
        if f and s[:, 0].min() < x0 - HEAD_OVER:
            loose.append(s)
            s = s[s[:, 0] >= x0 - HEAD_OVER]
            if len(s) < 2:
                continue
        if f:
            heads.append(len(out))
        out.append(s)
    if not loose:
        return strokes
    y = float(np.mean([s[:, 1].mean() for s in loose]))
    if not heads:
        s = max(loose, key=lambda s: np.ptp(s[:, 0]))
        s = s + [x0 - s[:, 0].min(), 0]
        return out + [s[s[:, 0] <= x1 + HEAD_OVER]]
    i = min(heads, key=lambda i: abs(out[i][:, 1].mean() - y))
    s = out[i]
    left = 0 if s[0, 0] <= s[-1, 0] else len(s) - 1
    if s[left, 0] > x0:
        tip = np.array([[x0, s[left, 1]]], s.dtype)
        out[i] = np.vstack([tip, s]) if left == 0 else np.vstack([s, tip])
    return out


def close_headline(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Extend the headline in a straight line to the left and right edges of the letters.

    Model H starts its headline after the first one or two letters, so the left part and the join with a ि hook
    are missing; the owner's headline runs over the whole word (2026-12-10: 9 of 15 tries covered under 75%).
    """
    flat = [i for i, s in enumerate(strokes) if _flat(s)]
    letters = [s for s in strokes if not _flat(s) and np.ptp(s, 0).max() >= MARK]  # a flat न is under MARK high
    if not flat or not letters:
        return strokes
    y = strokes[max(flat, key=lambda i: np.ptp(strokes[i][:, 0]))][:, 1].mean()
    flat = [i for i in flat if abs(strokes[i][:, 1].mean() - y) <= HEAD_BAND]  # not the bar of the ३ in आ
    letters += [s for i, s in enumerate(strokes) if _flat(s) and i not in flat]  # the low hump of ल: the line covers it
    x0, x1 = min(s[:, 0].min() for s in letters), max(s[:, 0].max() for s in letters)
    out = list(strokes)
    for side, x in ((0, x0), (1, x1)):
        i = (min if side == 0 else max)(flat, key=lambda i: out[i][:, 0].min() if side == 0 else out[i][:, 0].max())
        s = out[i]
        k = int(np.argmin(s[:, 0])) if side == 0 else int(np.argmax(s[:, 0]))
        if abs(s[k, 0] - x) <= HEAD_OVER:
            continue
        n = max(2, int(abs(s[k, 0] - x) / 0.01))
        piece = np.stack([np.linspace(x, s[k, 0], n), np.full(n, s[k, 1])], 1).astype(s.dtype)
        if k == 0:
            out[i] = np.vstack([piece[:-1], s])
        elif k == len(s) - 1:  # the pen goes on from the stroke's last point out to x
            out[i] = np.vstack([s, piece[::-1][1:]])
        else:  # the line ends inside the stroke (a hook back): the new part is its own stroke
            out.append(piece)
    return out


_OWNER_HEADS = None


def owner_heads(sessions: Path = Path(__file__).resolve().parents[2] / "data/sessions"):
    """(profiles, gaps, gap share) from the owner's Hindi words, read once.

    A profile is (u, wobble, slope) of a one-stroke headline: u from 0 to 1 along it, wobble the height off its
    straight line. gaps are the widths of real breaks between headline pieces in words with a break letter, and
    gap share the share of those words with a break (2026-12-11: 123 of 236, median width 0.16).
    """
    global _OWNER_HEADS
    if _OWNER_HEADS is None:
        from hw.sessions import load_sessions
        profiles, gaps, n, with_gap = [], [], 0, 0
        try:
            samples = load_sessions(sessions) if sessions.exists() else []
        except Exception:  # a bad session file must not stop writing: the plain line is used
            samples = []
        for x in samples:
            if x.script != "devanagari" or x.kind != "word":
                continue
            st = [np.array([[p["x"], p["y"]] for p in s], float) / x.line_pitch for s in x.strokes if len(s) > 1]
            f = sorted((s for s in st if _flat(s)), key=lambda s: s[:, 0].min())
            if len(f) == 1:
                h = f[0][np.argsort(f[0][:, 0])]
                u = (h[:, 0] - h[0, 0]) / np.ptp(h[:, 0])
                slope, cut = np.polyfit(h[:, 0], h[:, 1], 1)
                profiles.append((u, h[:, 1] - (slope * h[:, 0] + cut), float(slope)))
            if f and set(x.text) & BREAK_DEVA:
                n += 1
                g = [b[:, 0].min() - a[:, 0].max() for a, b in zip(f, f[1:])]
                g = [v for v in g if v > 0]
                with_gap += bool(g)
                gaps += g
        _OWNER_HEADS = (profiles, gaps, with_gap / n if n else 0.0)
    return _OWNER_HEADS


def join_headline(strokes: list[np.ndarray], gaps: list[tuple[float, float]] = (), profile=None) -> list[np.ndarray]:
    """Put one straight headline stroke in place of model H's headline pieces, with a gap over each (x0, x1).

    Model H draws the headline in 2 or 3 pieces at different heights; the owner draws one line, last, and breaks
    it only over letters such as ध and भ (2026-12-11: 60% of the owner's words have one headline stroke).
    """
    flat = [s for s in strokes if _flat(s)]
    if not flat:
        return strokes
    y = max(flat, key=lambda s: np.ptp(s[:, 0]))[:, 1].mean()
    head = [s for s in flat if abs(s[:, 1].mean() - y) <= HEAD_BAND]
    rest = [s for s in strokes if not any(s is h for h in head)]
    pts = np.vstack(head)
    # The line runs over all the letters: a piece end can stop short, as at the ३ bar of आ (2026-12-11).
    letters = [s for s in rest if np.ptp(s, 0).max() >= MARK]
    x0 = min([pts[:, 0].min()] + [s[:, 0].min() for s in letters])
    x1 = max([pts[:, 0].max()] + [s[:, 0].max() for s in letters])
    xs = np.append(np.arange(x0, x1, 0.01), x1)
    mid, y_mid = (x0 + x1) / 2, pts[:, 1].mean()
    # The line sits on the letters: model H's pieces can float above them (लोगों, 2026-12-11). Marks over the
    # headline (ि hook, े, ं) do not count.
    tops = [s[:, 1].min() for s in letters if abs(s[:, 1].min() - y_mid) < 0.1]
    if tops:
        y_mid = float(np.median(tops))
    if profile is None:  # a straight line through the pieces
        slope = float(np.clip(np.polyfit(pts[:, 0], pts[:, 1], 1)[0], -0.1, 0.1))
        ys = y_mid + slope * (xs - mid)
    else:  # one of the owner's headlines: its slope and wobble, not a ruler line (2026-12-11)
        u, wobble, slope = profile
        slope *= HEAD_TILT
        ys = y_mid + slope * (xs - mid) + np.interp((xs - x0) / max(x1 - x0, 1e-6), u, wobble)
    keep = np.ones(len(xs), bool)
    for g0, g1 in gaps:
        if g0 > x0 + 0.03:  # a gap at the start only cuts the line short: the owner rejected that in आधुनिक
            keep &= ~((xs > g0) & (xs < g1))
    out = []
    for run in np.split(np.arange(len(xs)), np.flatnonzero(np.diff(keep.astype(int))) + 1):
        if keep[run[0]] and np.ptp(xs[run]) >= 0.02:
            out.append(np.stack([xs[run], ys[run]], 1).astype(head[0].dtype))
    return rest + out


def break_gaps(off: np.ndarray, trace: list[int], word: str, rng=None, widths=(), share: float = 1.0
               ) -> list[tuple[float, float]]:
    """The (x0, x1) to leave without headline over break letters (BREAK_DEVA), from the left of the letter.

    With rng, a letter gets a gap at the owner's rate (share), as wide as one of the owner's gaps (widths), and
    never over its right stem. Without rng, every break letter gets a gap over all but its right stem.

    trace gives the character of each point; headline points do not count, because the headline is redrawn.
    """
    if len(trace) != len(off):
        return []
    pts = np.cumsum(off[:, :2].astype(float), axis=0)
    on_head = np.zeros(len(pts), bool)
    for idx in np.split(np.arange(len(pts)), np.flatnonzero(off[:, 2] > 0.5) + 1):
        if len(idx) > 1 and _flat(pts[idx]):
            on_head[idx] = True
    tr, gaps = np.array(trace), []
    for c, ch in enumerate(word):
        m = (tr == c) & ~on_head
        if ch in BREAK_DEVA and m.sum() >= 3:
            # The middle 60% of its points: the attention lags the pen, so a few ध points sit over the आ before it.
            a, b = np.percentile(pts[m, 0], [20, 80])
            if b - a <= STEM or (rng is not None and rng.random() >= share):
                continue
            w = b - STEM - a if rng is None or not len(widths) else min(float(rng.choice(widths)), b - STEM - a)
            gaps.append((a - 0.01, a + w))
    return gaps


def stray_stem(strokes: list[np.ndarray], word: str) -> bool:
    """True for a lone upright stem left of all letters in a word whose first akshara has no ि.

    The owner rejected a परिवार and a परीक्षा that start with such a stem (2026-12-11).
    """
    from hw.units import units
    letters = sorted((s for s in strokes if not _flat(s) and np.ptp(s, 0).max() >= MARK), key=lambda s: s[:, 0].min())
    if len(letters) < 2 or "ि" in units(word)[0]:
        return False
    s = letters[0]
    return (np.ptp(s[:, 0]) <= 0.04 and np.ptp(s[:, 1]) >= 0.15
            and s[:, 0].max() + 0.02 < min(t[:, 0].min() for t in letters[1:]))


def stems(strokes: list[np.ndarray]) -> list[float]:
    """The x of each upright stem: a straight down or up run at least 55% of the word's body height.

    A pen that goes down and back up the same stem gives one stem.
    """
    pts = np.vstack(strokes)
    body = np.percentile(pts[:, 1], 90) - np.percentile(pts[:, 1], 10)
    runs = []
    for s in strokes:
        d = np.diff(s, axis=0)
        k = np.hypot(d[:, 0], d[:, 1]) > 1e-3  # repeated points have no direction
        s, d = np.vstack([s[:1], s[1:][k]]), d[k]
        up = np.abs(d[:, 1]) > 2 * np.abs(d[:, 0])
        for run in np.split(np.arange(len(d)), np.flatnonzero(np.diff(up.astype(int))) + 1):
            if len(run) and up[run[0]]:
                seg = s[run[0]:run[-1] + 2]
                if np.ptp(seg[:, 1]) >= 0.55 * body:
                    runs.append((seg[:, 0].mean(), seg[:, 1].min(), seg[:, 1].max()))
    out = []
    for r in sorted(runs):
        if out and abs(r[0] - out[-1][0]) < 0.1 * body and r[1] < out[-1][2] and r[2] > out[-1][1]:
            o = out[-1]
            out[-1] = ((o[0] + r[0]) / 2, min(o[1], r[1]), max(o[2], r[2]))
        else:
            out.append(r)
    return [r[0] for r in out]


def stem_fault(strokes: list[np.ndarray], word: str) -> bool:
    """True when the try has clearly more or fewer stems than the owner writes in the word (विकास, महिला)."""
    return abs(len(stems(strokes)) - sum(STEM_WEIGHTS.get(c, 0) for c in word)) > STEM_SLACK


def hook_fault(strokes: list[np.ndarray], word: str) -> bool:
    """True when a ि hook does not come down onto a stem.

    The owner's rule (2026-12-11): the left end of the hook is nearer its stem than half the gap from that stem to
    the next stem. 96% of the owner's own ि words pass.
    """
    k = word.count("ि")
    flat = [s for s in strokes if _flat(s)]
    xs = stems(strokes)
    if not k or not flat or len(xs) < 2:
        return False
    top = max(flat, key=lambda s: np.ptp(s[:, 0]))[:, 1].mean()
    good = 0
    for s in strokes:
        above = s[s[:, 1] < top - 0.01]
        if _flat(s) or len(above) < 3 or top - s[:, 1].min() < POKE:
            continue
        left = above[np.argmin(above[:, 0]), 0]
        j = int(np.argmin([abs(x - left) for x in xs]))
        good += abs(left - xs[j]) < min(abs(xs[j] - x) for i, x in enumerate(xs) if i != j) / 2
    return good < k


def la_fault(strokes: list[np.ndarray], word: str) -> bool:
    """True when the humps of a word-start ल stay low: the ink left of the ल stem does not reach LA_REACH.

    The owner's ल humps reach 0.38 of the way from the baseline to the headline (median of 28 words); half of
    joined7's tries reach less than 0.29, and some are so low that they count as a headline piece (2026-12-12).
    """
    flat = [s for s in strokes if _flat(s)]
    if not word.startswith("ल") or not flat:
        return False
    top = max(flat, key=lambda s: np.ptp(s[:, 0]))[:, 1].mean()
    ink = [s for s in strokes if np.ptp(s, 0).max() >= MARK and not (_flat(s) and abs(s[:, 1].mean() - top) <= HEAD_BAND)]
    xs, k = stems(strokes), int(word.startswith("लि"))  # ि: the first stem is the ि stem, left of the ल
    if not ink or len(xs) <= k:
        return False
    pts = np.vstack(ink)
    base = np.percentile(pts[:, 1], 95)
    left = xs[k - 1] + 0.02 if k else -np.inf
    hump = pts[(pts[:, 0] > left) & (pts[:, 0] < xs[k] - 0.015) & (pts[:, 1] > top + 0.01)]
    return len(hump) >= 5 and (base - hump[:, 1].min()) < LA_REACH * (base - top)


def _flat(s: np.ndarray) -> bool:
    return np.ptp(s[:, 0]) >= HEAD_MIN and np.ptp(s[:, 1]) <= HEAD_FLAT * np.ptp(s[:, 0])


def headline_cover(strokes: list[np.ndarray]) -> float:
    """The share of the letters' width under a headline piece: 1.0 for a full headline, 0.0 for none.

    The owner rejected 12 of 50 words that OCR read; 10 of them have a cover under 0.75 (2026-12-06).
    """
    letters = [s for s in strokes if not _flat(s) and np.ptp(s, 0).max() >= MARK]
    if not letters:
        return 1.0
    xs = np.linspace(min(s[:, 0].min() for s in letters), max(s[:, 0].max() for s in letters), 200)
    under = np.zeros(len(xs), bool)
    for s in strokes:
        if _flat(s):
            under |= (xs >= s[:, 0].min()) & (xs <= s[:, 0].max())
    return float(under.mean())


def extra_marks(strokes: list[np.ndarray], word: str) -> int:
    """How many more strokes rise over the headline than the word's vowel signs, dots and reph need.

    The owner rejected an उनके whose उ stuck up over the headline like an e-matra (2026-12-06).
    """
    flat = [s for s in strokes if _flat(s)]
    if not flat:
        return 0
    top = max(flat, key=lambda s: np.ptp(s[:, 0]))[:, 1].mean()
    pokes = sum(not _flat(s) and top - s[:, 1].min() > POKE for s in strokes)
    return max(0, pokes - sum(ABOVE_DEVA.get(c, 0) for c in word) - word.count("र्"))


def looks_wrong(strokes: list[np.ndarray], word: str) -> bool:
    """True for the faults the owner rejects in a word that OCR reads: a short headline, an extra mark, low ल humps."""
    return (headline_cover(strokes) < HEAD_COVER or extra_marks(strokes, word) > 0 or stray_stem(strokes, word)
            or stem_fault(strokes, word) or hook_fault(strokes, word) or la_fault(strokes, word))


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


def drop_after_word(off: np.ndarray, trace: list[int], n: int) -> np.ndarray:
    """off without the strokes that start right of all the ink before them once the attention is past the word's
    n tokens.

    The model writes the word and a space, and may begin the next word close after it: model K's sheets had a short
    dash after ಪ್ರಕಾರ, ಸ್ನೇಹ and ಅಕ್ಕ (run 10, 2026-12-18) that drop_next_word kept, as it started too near.
    A late mark inside the word, such as the hook under ಧ, stays."""
    if len(trace) != len(off):
        return off
    x = np.cumsum(off[:, 0])
    for i in range(1, len(off)):
        if off[i - 1, 2] > 0.5 and trace[i] >= n and x[i] > x[:i].max():  # a new stroke starts at i
            return off[:i]
    return off


def spelled_ok(trace: list[int], n: int, word: str = "") -> bool:
    """True if the attention went over the n characters of the word in order: from 0, one at a time, to n - 1.

    The i-matra (ि) shares a place with the start of its akshara: a hand writes its stem before the letter, so the
    attention goes from the letter to ि and back. The strict order rejected 13 of 40 such tries (2026-12-09).
    """
    if "ि" in word or "र्" in word:
        from hw.units import units
        if not set(range(len(word))) <= set(trace):  # the ि must still get its turn: a missing ि is a known fault
            return False
        slot = []
        for u in units(word):
            start = len(set(slot))
            if "र्" in u:  # a reph akshara is read in pen order (data.spans): only the akshara order counts
                slot += [start] * len(u)
                continue
            for c in u:
                slot.append(start if c == "ि" else len(set(slot)))
        m = len(set(slot))
        trace, n = [slot[c] if c < len(word) else m + c - len(word) for c in trace], m
    seen = [c for i, c in enumerate(trace) if i == 0 or c != trace[i - 1]]
    return bool(seen) and seen[0] == 0 and all(b == a + 1 for a, b in zip(seen, seen[1:])) and seen[-1] >= n - 1


def write_word(net, norm: list[float], word: str, bias: float = 1.0, seed: int | None = None, view=None
               ) -> tuple[list[np.ndarray], bool]:
    """(strokes in pitch units, True if generation stopped at the step limit or failed the spelling check).

    A space follows the word: without it, generation stops while the pen still draws the last letter
    (an open o, a g without a tail). Model H words get the spelling check (Hindi spec 4) and then the OCR check:
    the first try that Apple Vision reads exactly, else the try it reads best. view(strokes) gives the image OCR
    reads; make_word passes the page look (size, slant, pen), because OCR reads a plain drawing differently. Model A words get neither,
    so the English output stays the same.
    """
    from hw.model.strokes import from_offsets
    script = getattr(net, "script", "roman")
    limit = MAX_POINTS_PER_CHAR * (len(word) + 1)
    if script == "roman":
        off = generate(net, norm, word + " ", bias, seed)
        return drop_stray_dots(drop_next_word(from_offsets(off)), word), len(off) >= limit
    if script == "kannada":  # no headline, and no OCR: Apple Vision has no Kannada (Kannada spec 5)
        # In place of model H's OCR check: the first try that looks like the word in a font as much as the owner's
        # own words do (kshape), else the try that looks most like it. The owner found unreadable tries (2026-12-15).
        from hw.model import kshape
        from hw.model.data import spans
        shape_limit, fonts = kannada_shape()
        best = None
        for t in range(SHAPE_TRIES if fonts else 1):
            for k in range(SPELL_TRIES):
                trace = []
                s = seed if (t, k) == (0, 0) or seed is None else seed * 1000 + t * 10 + k
                off = generate(net, norm, word + " ", bias, s, trace=trace)
                ok = spelled_ok(trace, len(spans(word, script))) and len(off) < limit
                if ok:
                    break
            strokes = drop_stray_dots(drop_next_word(from_offsets(drop_after_word(off, trace, len(spans(word, script))))),
                                      word, script)
            d = kshape.distance(strokes, word, list(fonts)) if fonts and strokes else 0.0
            score = (not ok, d > shape_limit, d)
            if best is None or score < best[0]:
                best = (score, strokes)
            if score[:2] == (False, False):
                break
        return best[1], best[0][0]
    best = None
    for t in range(OCR_TRIES):
        for k in range(SPELL_TRIES):
            trace: list[int] = []
            s = seed if (t, k) == (0, 0) or seed is None else seed * 1000 + t * 10 + k
            off = generate(net, norm, word + " ", bias, s, trace=trace)
            ok = spelled_ok(trace, len(word), word) and len(off) < limit
            if ok:
                break
        strokes = close_headline(drop_stray_dots(fit_headline(drop_next_word(from_offsets(off))), word, script))  # then marks left of it go
        wrong = looks_wrong(strokes, word)  # before the join: its gaps would count as a short headline
        profiles, widths, share = owner_heads()
        rng = np.random.default_rng(s)
        profile = profiles[rng.integers(len(profiles))] if profiles else None
        strokes = join_headline(strokes, break_gaps(off, trace, word, rng, widths, share), profile)
        wrong = wrong or la_fault(strokes, word)  # the join moves the headline: check the ल the page shows
        if OCR_TRIES == 1:
            return strokes, not ok
        got = ocr_text(view(strokes) if view else draw(strokes, pitch_px=80))
        if got is None:  # no Apple Vision (not macOS): keep the first try
            return strokes, not ok
        score = (_cer(unicodedata.normalize("NFD", word), got), wrong, not ok)
        if best is None or score < best[0]:
            best = (score, strokes)
        if score[:2] == (0, False):
            break
    return best[1], best[0][2]


def _cer(a: str, b: str) -> float:
    """Edit distance from a to b, per character of a."""
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1] / max(len(a), 1)


def ocr_text(img: np.ndarray) -> str | None:
    """What Apple Vision (hi-IN) reads in a word image, NFD and without spaces; None if OCR cannot run."""
    import tempfile
    from hw.notebook.ocr import OcrError, read_words
    ys, xs = np.nonzero(img.min(2) < 200)
    if len(ys):
        img = img[max(ys.min() - 20, 0):ys.max() + 20, max(xs.min() - 20, 0):xs.max() + 20]
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "w.png"
        cv2.imwrite(str(png), img)
        try:
            words = read_words(png, "hi-IN")
        except OcrError:
            return None
    return unicodedata.normalize("NFD", "".join(w["text"] for w in words).replace(" ", ""))


def make_word(net, norm: list[float], word: str, bias: float, seed: int | None, style: Style,
              rng: np.random.Generator, size: float = 1.0) -> Word:
    """One word with its leftmost ink at x = 0 and its baseline at y = 0, in the calibrated size and slant.

    Each word gets a random extra slant, and each stroke gets its own pen width from the notebook values.
    """
    from hw.model.calibrate import shear, word_baseline
    from hw.model.render import render
    slant = style.shear_deg + rng.normal(0, SLANT_SD)

    def place(strokes):
        strokes = shear([s * style.x_scale * size for s in strokes], slant)
        flat = [s for s in strokes if _flat(s)]
        if getattr(net, "script", "roman") == "devanagari" and flat:
            # The baseline from the headline: the ink estimate moved Hindi words 0.24 up and down, and the owner
            # never writes a word that far off the line (लगभग, 2026-12-12).
            y = max(flat, key=lambda s: np.ptp(s[:, 0]))[:, 1].mean()
            base = float(np.mean([s[:, 1].mean() for s in flat if abs(s[:, 1].mean() - y) <= HEAD_BAND])) + HEAD_DEPTH * size
        else:
            base = word_baseline(strokes)
        shift = np.array([-np.concatenate(strokes)[:, 0].min(), -base])
        return [s + shift for s in strokes]

    def view(strokes):  # the word as the page draws it, for the OCR check
        placed = place(strokes)
        return render([Word(placed, [float(np.median(style.thickness))] * len(placed))], style, 0)
    strokes, hit = write_word(net, norm, word, bias, seed, view=view)
    widths = [float(v) for v in rng.choice(style.thickness, len(strokes))]
    return Word(place(strokes), widths, hit)


def write_line(net, norm: list[float], text: str, bias: float, seed: int | None, style: Style) -> list[Word]:
    """Words in pitch units with the ruled line at y = 0. Each word is generated on its own: the model
    keeps its place in a single word, but it drops and adds letters in a long line.

    Size and slant come from the calibration; the pen width of each stroke, the gap and the baseline offset are notebook samples.
    """
    rng = np.random.default_rng(seed)
    words, right = [], 0.0
    for i, w in enumerate(text.split()):
        word = make_word(net, norm, w, bias, None if seed is None else seed * 1000 + i, style, rng)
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
    thick_px = thick_px or max(1, round(pitch_px * PEN_MM / GAP_MM) - 1)  # cv2 draws about one pixel wider than asked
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


def sheet_words(sessions: Path, script: str = "roman") -> list[str]:
    """20 check words that the owner never wrote, so the sheet shows new words."""
    pool = {"devanagari": SHEET_WORDS_DEVA, "kannada": SHEET_WORDS_KAN}.get(script, SHEET_WORDS)
    seen = set()
    if Path(sessions).exists():
        seen = {w.lower() for s in load_sessions(sessions) for w in s.text.split()}
    return [w for w in pool if w not in seen][:20]
