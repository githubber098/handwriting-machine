"""IIIT-INDIC-HW-WORDS-Hindi word scans traced into pen paths, to train model H on real handwriting shapes.

The set has 70,000 scans of Hindi words by many writers (Hugging Face c3rl/IIIT-INDIC-HW-WORDS-Hindi, research
use only, so it stays in data/). Scans have no pen order: the CPAR tracer guesses it, as for the font words.
2026-12-06: OCR reads 31 of 60 scans and 29 of their traced paths, so the tracer keeps the words readable.
"""
import signal
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from hw.model.brush import MAX_POINTS
from hw.model.cpar import glyph_strokes
from hw.model.data import DEVA_VOCAB
from hw.model.fontwords import save
from hw.model.strokes import simplify, to_offsets

MIN_INK = 15  # pixels: smaller specks are paper dirt
SLOW = 20  # s: a scan that takes longer is skipped (some hung prep-iiit all night on 2026-12-09)


def _page_edge(s, w: int, h: int) -> bool:
    """A thin line that touches the scan border: the edge of the page or of the next word, not ink."""
    touches = s[0] == 0 or s[1] == 0 or s[0] + s[2] >= w or s[1] + s[3] >= h
    return bool(touches and min(s[2], s[3]) <= 8)


def ink_of(img: bytes) -> np.ndarray:
    """Ink mask of a scan (Otsu threshold), cut to the ink, without specks and page edges."""
    g = cv2.GaussianBlur(cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_GRAYSCALE), (3, 3), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    h, w = m.shape
    keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= MIN_INK and not _page_edge(st[i], w, h)])
    ys, xs = np.nonzero(keep)
    return keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else keep[:0, :0]


def _slow(*_):
    raise TimeoutError


def word_item(job: tuple, height: float, step: float):
    """(text, offsets, key) for one (text, scan bytes, key), or None when nothing can be traced."""
    text, img, key = job
    signal.signal(signal.SIGALRM, _slow)
    signal.alarm(SLOW)
    try:
        ink = ink_of(img)
        strokes = glyph_strokes(ink, height, step) if ink.size else []
    except TimeoutError:
        print("slow scan skipped:", key, flush=True)
        return None
    finally:
        signal.alarm(0)
    if not strokes:
        return None
    off = to_offsets(simplify(strokes))
    return (text, off, key) if len(off) <= MAX_POINTS else None


def _jobs(parquets: list[Path]):
    import pyarrow.parquet as pq
    for p in parquets:
        row = 0
        for b in pq.ParquetFile(p).iter_batches(batch_size=512, columns=["image", "text"]):
            for img, text in zip(b.column("image").to_pylist(), b.column("text").to_pylist()):
                text = text.strip()
                if text and all(c in DEVA_VOCAB for c in text):
                    yield text, img["bytes"], f"iiit/{p.stem}/{row}"
                row += 1


def prep(parquets: list[Path], out: Path, height: float, step: float) -> dict:
    """Every scan with only model H characters, traced at the owner's size, saved in the BRUSH npz layout."""
    with Pool() as pool:
        got = list(pool.imap(partial(word_item, height=height, step=step), _jobs(parquets), chunksize=32))
    items = [r for r in got if r]
    save(items, out, height)
    return {"words": len(items), "skipped": len(got) - len(items)}
