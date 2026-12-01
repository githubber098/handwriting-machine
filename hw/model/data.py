"""Training items for model A: text plus offset sequence, in pitch units (spec 6.1 A)."""
import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hw.model.strokes import simplify, to_offsets
from hw.sessions import load_sessions

VOCAB = " !\"#$%&'()*+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz"
# Model H (Hindi spec 4). Do not change the order after a model is trained on it: the ids come from it.
DEVA_VOCAB = " !\"'(),-./0123456789:;?" + "".join(
    chr(c) for c in range(0x0900, 0x0971) if unicodedata.name(chr(c), "")) + "\u200c\u200d"
VOCABS = {"roman": VOCAB, "devanagari": DEVA_VOCAB}
TWO_LINES = 1.6  # a sample taller than this (in pitch) covers 2 lines, and its line split is not known


class VocabError(ValueError):
    pass


def encode(text: str, script: str = "roman") -> np.ndarray:
    """Character ids from 1; 0 is padding."""
    vocab = VOCABS[script]
    bad = sorted({c for c in text if c not in vocab})
    if bad:
        model = "model A" if script == "roman" else "model H"
        raise VocabError(f"{model} cannot write these characters: {' '.join(bad)}")
    return np.array([vocab.index(c) + 1 for c in text], np.int64)


@dataclass
class Item:
    text: str
    offsets: np.ndarray
    key: str  # prompt_id or IAM line id: the split uses it


def owner_items(sessions: Path, script: str = "roman") -> list[Item]:
    out = []
    for s in load_sessions(sessions):
        if s.script != script or s.kind == "free":
            continue
        strokes = [np.array([[p["x"], p["y"]] for p in st], float) / s.line_pitch for st in s.strokes]
        ys = np.concatenate(strokes)[:, 1]
        if ys.max() - ys.min() > TWO_LINES:
            continue
        out.append(Item(s.text, to_offsets(simplify(strokes)), s.prompt_id))
    return out


def split(items: list[Item], val_share: float) -> tuple[list[Item], list[Item]]:
    """By key, so one prompt is never in both sets. The split is the same in every run."""
    def is_val(i: Item) -> bool:
        return int(hashlib.sha1(i.key.encode()).hexdigest(), 16) % 1000 < val_share * 1000
    return [i for i in items if not is_val(i)], [i for i in items if is_val(i)]
