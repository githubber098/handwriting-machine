"""Common corpus words rendered in handwriting-style Devanagari fonts and traced into pen paths, to train model H.

The fonts shape matras and conjuncts correctly, so every word is spelled right. The pen order is the
CPAR tracer's guess, so the owner's samples still teach the real order (Hindi spec 4, 2026-12-05).
"""
import random
import re
import subprocess
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from hw.model.brush import MAX_POINTS
from hw.model.cpar import glyph_strokes
from hw.model.data import DEVA_VOCAB
from hw.model.strokes import simplify, to_offsets

FONT_PX = 128  # the body of a word is then about the size of the CPAR letters the tracer was tuned on


def render(word: str, font: Path, rng: random.Random) -> np.ndarray:
    """Ink mask of the word, with a random slant and width (hb-view does the Devanagari shaping)."""
    png = subprocess.run(["hb-view", f"--font-size={FONT_PX}", "--margin=12", "--output-format=png",
                          "-o", "/dev/stdout", str(font), word], capture_output=True, check=True).stdout
    g = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    sh, sx = rng.uniform(-0.25, 0.1), rng.uniform(0.85, 1.15)
    m = np.float32([[sx, -sh, max(0.0, sh) * h + 4], [0, 1, 0]])
    return cv2.warpAffine(g, m, (int(w * sx + abs(sh) * h + 8), h), borderValue=255) < 128


def word_item(job: tuple, height: float, step: float):
    """(text, offsets, key) for one (word, font, seed), or None when nothing can be traced."""
    word, font, seed = job
    strokes = glyph_strokes(render(word, Path(font), random.Random(seed)), height, step)
    if not strokes:
        return None
    off = to_offsets(simplify(strokes))
    return (word, off, f"font/{Path(font).stem}/{seed}") if len(off) <= MAX_POINTS else None


def top_words(text: str, n: int) -> list[str]:
    """The n most common words that model H can write."""
    words = Counter(w for w in re.findall(r"[ऀ-ॿ]+", text) if all(c in DEVA_VOCAB for c in w))
    return [w for w, _ in words.most_common(n)]


def prep(text: str, fonts: list[Path], out: Path, height: float, step: float, n: int = 10_000, per: int = 2) -> dict:
    """The n most common words, each in `per` random fonts, saved in the BRUSH npz layout (read with brush.items)."""
    rng = random.Random(0)
    jobs = [(w, str(f), rng.randrange(1 << 30)) for w in top_words(text, n) for f in rng.sample(fonts, per)]
    with Pool() as p:
        items = [r for r in p.imap(partial(word_item, height=height, step=step), jobs, chunksize=64) if r]
    save(items, out, height)
    return {"words": len(items), "skipped": len(jobs) - len(items)}


def save(items: list[tuple], out: Path, height: float) -> None:
    """(text, offsets, key) items in the BRUSH npz layout (read with brush.items)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, points=np.concatenate([o for _, o, _ in items]) if items else np.zeros((0, 3), np.float32),
             starts=np.cumsum([0] + [len(o) for _, o, _ in items]), texts=np.array([t for t, _, _ in items], str),
             keys=np.array([k for _, _, k in items], str), scale=height)
