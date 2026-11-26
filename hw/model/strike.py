"""Strike-outs in the owner's three kinds (owner decision 2026-11-26; replaces spec 6.6 "then writes the correct word").

The owner's text is always the final text. A small word model, trained on the Roman corpus in under a second,
invents the struck first draft: no language model is needed.
"""
from collections import Counter

import numpy as np

from hw.model.data import VOCAB
from hw.model.render import Style, Word
from hw.ngrams import words_of

# Counted by hand on the 17 struck boxes of the 6 checked notebook pages (2026-11-26).
KINDS = {"above": 7, "delete": 6, "start": 2}  # correction above; struck word, text goes on; struck first letters
ABOVE_RUN = {1: 4, 2: 2, 3: 1}                 # struck draft words under a correction
ABOVE_WORDS = {1: 6, 2: 1}                     # real words written above them
TRIES = 20


def _pick(counts: dict, rng: np.random.Generator):
    keys = list(counts)
    p = np.array([counts[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _bare(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


class Drafts:
    """Word counts after each 2-word and 1-word context."""

    def __init__(self, tri: dict, bi: dict, uni: Counter):
        self.tri, self.bi, self.uni = tri, bi, uni

    @classmethod
    def train(cls, text: str) -> "Drafts":
        ws = [w for w in words_of(text, "roman") if all(c in VOCAB for c in w)]
        tri, bi = {}, {}
        for a, b, c in zip(ws, ws[1:], ws[2:]):
            tri.setdefault((a, b), Counter())[c] += 1
        for a, b in zip(ws, ws[1:]):
            bi.setdefault(a, Counter())[b] += 1
        return cls(tri, bi, Counter(ws))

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
        for _ in range(TRIES):
            ctx, out = list(ctx0), []
            for _ in range(n):
                out.append(self._next(ctx, rng))
                ctx.append(out[-1])
            if out == target or (new_letter and out[0][:1] == target[0][:1]):
                continue
            if real and real[0][:1].isupper():
                out[0] = out[0][:1].upper() + out[0][1:]
            return out
        return None


def pick_shape(style: Style, rng) -> str:
    return _pick(style.strike_shapes, rng) if style.strike_shapes else "single"


SCRIBBLE_STEP = 0.05  # pitch between the turns of a scribble; the owner's scribbles are dense


def strike(word: Word, shape: str, rng) -> Word:
    """The word with a strike-out drawn over it, through the middle of its letters, in the pen width of the word.

    The middle is the median height of the ink: most ink is in the letter bodies, so ascenders do not lift it.
    """
    pts = np.concatenate(word.strokes)
    lo, hi = pts[:, 0].min() - 0.1, pts[:, 0].max() + 0.1
    mid = float(np.clip(np.median(pts[:, 1]), -0.35, -0.03))
    pen = float(np.median(word.widths))
    if shape == "scribble":
        half = int((hi - lo) / SCRIBBLE_STEP)
        x = np.linspace(lo, hi, half + 1)
        x = np.concatenate([x, x[::-1][1:]])  # across and back, as a pen scribbles
        up = np.arange(len(x)) % 2 == 1
        y = np.where(up, mid - 0.12, mid + 0.09) + rng.normal(0, 0.02, len(x))
        x = np.clip(x + rng.normal(0, 0.015, len(x)), lo, hi)
        new = [np.column_stack([x, np.clip(y, -0.35, 0.0)])]
    else:
        xs = np.linspace(lo, hi, 12)
        y0 = mid + rng.uniform(-0.03, 0.03)
        tilt = np.tan(np.radians(rng.uniform(-3, 3)))
        rows = [-0.04, 0.04] if shape == "double" else [0.0]
        new = [np.column_stack([xs, np.minimum(y0 + d + tilt * (xs - (lo + hi) / 2) + rng.normal(0, 0.005, len(xs)), 0.0)])
               for d in rows]
    return Word(word.strokes + new, word.widths + [pen] * len(new), word.hit_limit)


def plan_edits(words: list[str | None], style: Style, drafts: Drafts, rng, on: bool) -> list:
    """The tokens with strike-out events before the real words they belong to.

    ("above", draft_words, n_real): the next n_real real words go above the struck draft.
    ("delete", [draft_word]) and ("start", [first_letters]): the struck draft, then the real word on the line.
    An event that cannot be made moves to the next word, so the rate stays near the notebook rate.
    """
    if not on:
        return list(words)
    out, pending, prev, taken = [], False, [], 0
    for i, w in enumerate(words):
        if taken:  # this word goes above the draft of an earlier event
            taken -= 1
        elif w is not None and (rng.random() < style.strike_rate or pending):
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
                    event = d and ("start", [d[0][:int(rng.integers(1, 3))]])
                if event:
                    out.append(event)
                    pending = False
                    taken = event[2] - 1 if event[0] == "above" else 0
        out.append(w)
        if w is not None:
            prev = (prev + [w])[-2:]
    return out
