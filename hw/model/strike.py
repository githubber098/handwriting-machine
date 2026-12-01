"""Strike-outs in the owner's three kinds (owner decision 2026-11-26; replaces spec 6.6 "then writes the correct word").

The owner's text is always the final text. A small word model, trained on the Roman corpus in under a second,
invents the struck first draft: no language model is needed.
"""
import unicodedata
from collections import Counter

import numpy as np

from hw.model.data import VOCABS
from hw.model.render import Style, Word
from hw.ngrams import words_of
from hw.units import units

# Counted by hand on the 17 struck boxes of the 6 checked notebook pages (2026-11-26).
KINDS = {"above": 7, "delete": 6, "start": 2}  # correction above; struck word, text goes on; struck first letters
ABOVE_RUN = {1: 4, 2: 2, 3: 1}                 # struck draft words under a correction
ABOVE_WORDS = {1: 6, 2: 1}                     # real words written above them
TRIES = 20
MIN_PER_PAGE = 2   # owner (2026-11-26): at least 2 strike-outs on a page
PAGE_WORDS = 300   # about one full page of words
SLIP_SHARE = 0.5   # Hindi drafts: this share tries a matra slip first (Hindi spec 6)
SWAPS = {"ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु"}
NASAL = "ंँ"


def _pick(counts: dict, rng: np.random.Generator):
    keys = list(counts)
    p = np.array([counts[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _is_letter(c: str) -> bool:
    return c.isalnum() or unicodedata.category(c)[0] == "M"  # Devanagari matras are marks, not letters


def _bare(word: str) -> str:
    return "".join(c for c in word.lower() if _is_letter(c))


def matra_slip(word: str, rng) -> str | None:
    """One mistake Hindi writers make: a short or long matra swap, a lost nasal mark, or an added anusvara."""
    out = [word[:i] + SWAPS[c] + word[i + 1:] for i, c in enumerate(word) if c in SWAPS]
    out += [word[:i] + word[i + 1:] for i, c in enumerate(word) if c in NASAL]
    if word and word[-1] not in NASAL + "्" and _is_letter(word[-1]):
        out.append(word + "ं")
    return out[int(rng.integers(len(out)))] if out else None


class Drafts:
    """Word counts after each 2-word and 1-word context."""

    def __init__(self, tri: dict, bi: dict, uni: Counter, script: str = "roman"):
        self.tri, self.bi, self.uni, self.script = tri, bi, uni, script

    @classmethod
    def train(cls, text: str, script: str = "roman") -> "Drafts":
        vocab = VOCABS[script]
        ws = [w for w in words_of(text, script)
              if w and w[0].isalpha() and all((c.isalpha() or unicodedata.category(c)[0] == "M") and c in vocab for c in w)]  # no "41st" drafts
        tri, bi = {}, {}
        for a, b, c in zip(ws, ws[1:], ws[2:]):
            tri.setdefault((a, b), Counter())[c] += 1
        for a, b in zip(ws, ws[1:]):
            bi.setdefault(a, Counter())[b] += 1
        return cls(tri, bi, Counter(ws), script)

    def _next(self, ctx: list[str], rng) -> str:
        if len(ctx) >= 2 and tuple(ctx[-2:]) in self.tri:
            return _pick(self.tri[tuple(ctx[-2:])], rng)
        if ctx and ctx[-1] in self.bi:
            return _pick(self.bi[ctx[-1]], rng)
        return _pick(self.uni, rng)

    def draft(self, prev: list[str], real: list[str], n: int, rng, new_letter: bool = False) -> list[str] | None:
        """n words that could follow prev but are not the real words. new_letter: the first letter differs too."""
        ctx0 = [_bare(w) for w in prev]
        target = [_bare(w) for w in real[:n]]
        if self.script == "devanagari" and n == 1 and target and rng.random() < SLIP_SHARE:
            slip = matra_slip(target[0], rng)
            if slip and slip != target[0] and not (new_letter and slip[:1] == target[0][:1]):
                return [slip]
        for _ in range(TRIES):
            ctx, out = list(ctx0), []
            for _ in range(n):
                out.append(self._next(ctx, rng))
                ctx.append(out[-1])
            if out == target or (new_letter and out[0][:1] == target[0][:1]):
                continue
            if self.script == "roman" and real and real[0][:1].isupper():
                out[0] = out[0][:1].upper() + out[0][1:]
            return out
        return None


Z_MAX_LETTERS = 6  # owner (2026-11-27): longer words get a single cut, not a z


def pick_shape(style: Style, rng, word: str = "") -> str:
    """single, double or z. The owner's scribble tags were pointers and dashes; the owner wants a z cut there."""
    shapes = {("z" if k == "scribble" else k): v for k, v in style.strike_shapes.items()}
    shape = _pick(shapes, rng) if shapes else "single"
    return "single" if shape == "z" and len(units(word)) > Z_MAX_LETTERS else shape  # aksharas for Hindi


def _line(x0: float, x1: float, y0: float, y1: float, rng, n: int = 14) -> np.ndarray:
    """A hand-drawn line: a slight bow, a slow wave and a small wobble, not a ruler line (owner, 2026-11-27)."""
    t = np.linspace(0, 1, n)
    pts = np.column_stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t])
    length = max(np.hypot(x1 - x0, y1 - y0), 1e-9)
    normal = np.array([-(y1 - y0), x1 - x0]) / length
    bow = rng.normal(0, 0.03) * np.sin(np.pi * t)
    wave = rng.uniform(0.008, 0.02) * np.sin(2 * np.pi * rng.uniform(1, 2.5) * t + rng.uniform(0, 2 * np.pi))
    pts += (bow + wave)[:, None] * normal
    pts[1:-1] += rng.normal(0, 0.006, (n - 2, 2))
    return pts


def strike(word: Word, shape: str, rng) -> Word:
    """The word with a strike-out drawn over it, through the middle of its letters, in the pen width of the word.

    The middle is the median height of the ink: most ink is in the letter bodies, so ascenders do not lift it.
    single and double are straight cuts; z is two cuts joined by a diagonal, drawn as one stroke. Each cut
    gets its own overshoot, tilt and wobble, and a z runs left or right (owner, 2026-11-26: z cuts looked too neat).
    """
    pts = np.concatenate(word.strokes)
    lo, hi = pts[:, 0].min(), pts[:, 0].max()
    mid = float(np.clip(np.median(pts[:, 1]), -0.35, -0.03))
    pen = float(np.median(word.widths))
    # The owner's single cuts rise to the right (notebook median 2 degrees, 2026-11-27); y points down.
    tilt = -np.tan(np.radians(rng.uniform(0, 8))) if shape == "single" else np.tan(np.radians(rng.uniform(-5, 5)))
    def ends():
        return lo - rng.uniform(0.0, 0.2), hi + rng.uniform(0.0, 0.2)
    if shape == "z":
        gap = rng.uniform(0.11, 0.2)  # bent lines need more room, so the two cuts stay apart
        top, bottom = mid - gap / 2, mid + gap / 2
        (a0, a1), (b0, b1) = ends(), ends()
        z = np.concatenate([_line(a0, a1, top, top, rng), _line(a1, b0, top, bottom, rng)[1:],
                            _line(b0, b1, bottom, bottom, rng)[1:]])
        if rng.random() < 0.5:  # drawn from the right
            z[:, 0] = lo + hi - z[:, 0]
        new = [z]
    else:
        rows = [-0.04, 0.04] if shape == "double" else [0.0]
        new = []
        for d in rows:
            x0, x1 = ends()
            y0 = mid + d + rng.uniform(-0.03, 0.03)
            new.append(_line(x0, x1, y0, y0, rng))
    cx = (lo + hi) / 2
    new = [np.column_stack([c[:, 0], np.minimum(c[:, 1] + tilt * (c[:, 0] - cx), 0.0)]) for c in new]
    return Word(word.strokes + new, word.widths + [pen] * len(new), word.hit_limit)


def plan_edits(words: list[str | None], style: Style, drafts: Drafts, rng, on: bool) -> list:
    """The tokens with strike-out events before the real words they belong to.

    ("above", draft_words, n_real): the next n_real real words go above the struck draft.
    ("delete", [draft_word]) and ("start", [first_letters]): the struck draft, then the real word on the line.
    An event that cannot be made moves to the next word, so the rate stays near the notebook rate.
    """
    if not on:
        return list(words)
    hits = [w is not None and rng.random() < style.strike_rate for w in words]
    real = [i for i, w in enumerate(words) if w is not None and w[:1].isalpha()]
    need = MIN_PER_PAGE * -(-len(real) // PAGE_WORDS)
    if real and sum(hits) < need:  # spread the missing events over the text
        for i in rng.choice(real, min(need, len(real)), replace=False)[:need - sum(hits)]:
            hits[i] = True
    out, pending, prev, taken = [], False, [], 0
    for i, w in enumerate(words):
        if taken:  # this word goes above the draft of an earlier event
            taken -= 1
        elif w is not None and (hits[i] or pending):
            pending = True
            if w[:1].isalpha():
                run = []
                for t in words[i:]:
                    if t is None:
                        break
                    run.append(t)
                kind = _pick(KINDS, rng)
                if kind == "above":
                    n, n_real = _pick(ABOVE_RUN, rng), min(_pick(ABOVE_WORDS, rng), len(run))
                    d = drafts.draft(prev, run, n, rng)
                    event = d and ("above", d, n_real)
                elif kind == "delete":
                    d = drafts.draft(prev, run, 1, rng)
                    event = d and ("delete", d)
                else:
                    d = drafts.draft(prev, run, 1, rng, new_letter=True)
                    event = d and ("start", ["".join(units(d[0])[:int(rng.integers(1, 3))])])
                if event:
                    out.append(event)
                    pending = False
                    taken = event[2] - 1 if event[0] == "above" else 0
        out.append(w)
        if w is not None:
            prev = (prev + [w])[-2:]
    return out
