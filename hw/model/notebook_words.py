"""The owner's checked Devanagari notebook words, traced into pen paths, to train model H.

A word photo has no pen order, so the CPAR tracer guesses it (letters left to right, headline last).
The words are scaled like the CPAR letters: the owner's median iPad word height and point step.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from hw.model.brush import MAX_POINTS
from hw.model.cpar import SIZE, glyph_strokes
from hw.model.data import DEVA_VOCAB
from hw.model.strokes import simplify, to_offsets
from hw.notebook.ink import ink_mask
from hw.notebook.page import RuledLines


def _crop(ink: np.ndarray, b: dict, pitch: float) -> np.ndarray:
    """The box's ink at SIZE px per line gap (the size the tracer was tuned on). Blur and a close join the
    gaps that a thin pen leaves in a photo."""
    m = ink[max(b["y"] - 4, 0):b["y"] + b["h"] + 4, max(b["x"] - 4, 0):b["x"] + b["w"] + 4].astype(np.uint8) * 255
    k = SIZE / pitch
    m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    m = cv2.morphologyEx(cv2.GaussianBlur(m, (7, 7), 0), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return m > 90


def word_items(label: dict, ink: np.ndarray, page: str, height: float, step: float) -> list[tuple]:
    """(text, offsets, key) for each word of a checked Devanagari page: not struck out, with a text model H
    can write, and with ink to trace."""
    if not label.get("checked") or label.get("script") != "devanagari":
        return []
    out = []
    for i, b in enumerate(label["words"]):
        text = b.get("text", "")
        if b.get("strike") or not text or any(c not in DEVA_VOCAB for c in text):
            continue
        strokes = glyph_strokes(_crop(ink, b, label["pitch"]), height, step)
        if not strokes:
            continue
        off = to_offsets(simplify(strokes))
        if len(off) <= MAX_POINTS:
            out.append((text, off, f"notebook/{page}/{i}"))
    return out


def prep(labels: Path, pages: Path, out: Path, height: float, step: float) -> dict:
    """All checked Devanagari notebook words as items, saved in the BRUSH npz layout (read with brush.items)."""
    seqs, texts, keys = [], [], []
    for f in sorted(Path(labels).glob("*.json")):
        label = json.loads(f.read_text(encoding="utf-8"))
        if not label.get("checked") or label.get("script") != "devanagari":
            continue
        img = cv2.imread(str(Path(pages) / label["page"]))
        ink = ink_mask(img, RuledLines(label["ruled_ys"], label["pitch"], 0.0, label["x0"], label["x1"]))
        for text, off, key in word_items(label, ink, f.stem, height, step):
            seqs.append(off); texts.append(text); keys.append(key)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, points=np.concatenate(seqs) if seqs else np.zeros((0, 3), np.float32),
             starts=np.cumsum([0] + [len(s) for s in seqs]), texts=np.array(texts, str),
             keys=np.array(keys, str), scale=height)
    return {"words": len(seqs)}
