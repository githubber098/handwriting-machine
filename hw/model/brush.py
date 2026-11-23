"""The BRUSH online handwriting set (Kotani et al. 2020) as pretraining items (spec 6.1 A).

BRUSH is for non-commercial research only. It stays in data/brush/ and never goes into git.
Each file in the zip is a pickle of [text, drawing (N, 3) = x, y, end flag, labels]. y points down.
"""
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

from hw.model.data import VOCAB, Item
from hw.model.strokes import simplify, to_offsets
from hw.sessions import load_sessions

MAX_POINTS = 1500
# A pickle can run any code. These are the only globals a BRUSH file needs (numpy 1 and numpy 2 names).
_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"), ("numpy", "dtype")}


class _Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"BRUSH file wants {module}.{name}: refused")
        return super().find_class(module, name)


def load(src: Path) -> list[tuple[str, str, list[np.ndarray]]]:
    """(writer/drawing, text, strokes in pixels). Reads the zip directly; the resampled copies are skipped."""
    out = []
    with zipfile.ZipFile(src) as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) != 3 or not parts[2].isdigit():
                continue
            text, d, _ = _Safe(io.BytesIO(z.read(name))).load()
            ends = np.flatnonzero(d[:, 2]) + 1
            strokes = [s[:, :2] for s in np.split(d, ends) if len(s)]
            out.append((f"{parts[1]}/{parts[2]}", str(text), strokes))
    return out


def _range(ys: np.ndarray) -> float:
    return float(np.percentile(ys, 90) - np.percentile(ys, 10))


def prep(src: Path, out: Path, sessions: Path) -> dict:
    """Scale each line so its 10-90 percentile y range equals the owner median for words, in pitch units."""
    owner = [_range(np.array([p["y"] for st in s.strokes for p in st]) / s.line_pitch)
             for s in load_sessions(sessions) if s.script == "roman" and s.kind == "word"]
    scale = float(np.median(owner))
    counts = {"lines": 0, "skipped_vocab": 0, "skipped_long": 0}
    seqs, texts, keys = [], [], []
    for key, text, strokes in load(src):
        if any(c not in VOCAB for c in text):
            counts["skipped_vocab"] += 1
            continue
        r = _range(np.concatenate(strokes)[:, 1])
        if r <= 0:
            continue
        offsets = to_offsets(simplify([s * (scale / r) for s in strokes]))
        if len(offsets) > MAX_POINTS:
            counts["skipped_long"] += 1
            continue
        seqs.append(offsets)
        texts.append(text)
        keys.append(f"brush/{key}")
    counts["lines"] = len(seqs)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, points=np.concatenate(seqs) if seqs else np.zeros((0, 3), np.float32),
             starts=np.cumsum([0] + [len(s) for s in seqs]), texts=np.array(texts, str),
             keys=np.array(keys, str), scale=scale)
    return counts


def items(npz: Path) -> list[Item]:
    with np.load(npz, allow_pickle=False) as f:
        pts, st = f["points"], f["starts"]
        return [Item(str(t), pts[st[i]:st[i + 1]], str(k)) for i, (t, k) in enumerate(zip(f["texts"], f["keys"]))]
