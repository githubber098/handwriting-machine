"""Goal training data for model H: its own words that Apple Vision reads exactly (2026-12-06).

Model H writes common Hindi words. Only the tries that OCR reads exactly, with a headline over almost all letters and no extra mark over it, are kept, after the
headline fix, so a finetune on them teaches the model letters that read correctly and a closed headline.
The legibility check words (top_words 2000 to 3000) and the sheet words are left out, so the check stays fair.

Speed: one Vision process reads a whole shard of images (0.03 s per image against 0.45 s for one process per image),
and several worker processes write words in parallel. Each shard is saved to its own file, so a stop or crash loses at most one shard per worker.
"""
import json
import multiprocessing as mp
import subprocess
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from hw.model.brush import items as npz_items
from hw.model.fontwords import save, top_words
from hw.model.strokes import to_offsets
from hw.model.write import SHEET_WORDS_DEVA, draw, looks_wrong

ROUNDS = 3  # rounds of tries per word; a word stops when it has `keep` tries
_NET = _NORM = None


def words_for(text: str, n: int) -> list[str]:
    """The n most common words of 3 or more letters (vowel signs do not count) and at most 10 characters, not in the legibility check or on the sheet.

    OCR passes almost every short word (99 of 100 tries of the top 50 words, bad drawings too), so they teach nothing.
    """
    top = top_words(text, 10**6)
    check = set(top[2000:3000])
    return [w for w in top if sum(unicodedata.category(c) == "Lo" for c in w) >= 3 and len(w) <= 10 and "।" not in w
            and w not in check and w not in SHEET_WORDS_DEVA][:n]


def words_for_kannada(text: str, n: int) -> list[str]:
    """The n most common Kannada words of 3 or more aksharas and at most 12 characters, not on the sheet.

    Words of 1 or 2 aksharas are left out, as for Hindi: they teach little."""
    from hw.model.kprep import top_words as kan_top
    from hw.model.write import SHEET_WORDS_KAN
    from hw.units import units
    top = kan_top(text, 10**6)
    check = set(top[2000:3000])
    return [w for w in top if len(units(w)) >= 3 and len(w) <= 12 and w not in check and w not in SHEET_WORDS_KAN][:n]


def size_ok(strokes: list[np.ndarray], word: str, size: tuple) -> bool:
    """Model K's check in place of OCR (no OCR reads Kannada): the word's width per akshara is in the owner's
    (low, high) range, and its 10-90 percentile height is 0.6 to 1.6 times the owner's. A skipped or repeated
    letter is the spelling check's job; this check finds scribbles, run-on tails and squashed words.
    size (low, high, height, shape limit, font paths) also needs the shape check (kshape)."""
    from hw.units import units
    lo, hi, height = size[:3]
    p = np.concatenate(strokes)
    h = float(np.percentile(p[:, 1], 90) - np.percentile(p[:, 1], 10))
    if not (lo <= float(np.ptp(p[:, 0])) / len(units(word)) <= hi and 0.6 * height <= h <= 1.6 * height):
        return False
    if len(size) > 3:  # (..., shape limit, fonts): the word must look like itself in a font (kshape)
        from hw.model.kshape import distance
        return distance(strokes, word, [Path(f) for f in size[4]]) <= size[3]
    return True


def ocr_many(pngs: list[str]) -> dict[str, str]:
    """NFD text without spaces that Apple Vision (hi-IN) reads in each image, from one process; an image with no text maps to ""."""
    from hw.notebook.ocr import _tool
    r = subprocess.run([str(_tool()), "hi-IN", *pngs], capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise RuntimeError(f"OCR failed: {r.stderr.strip()[-300:] or r.returncode}")
    got = defaultdict(str)
    for t in map(json.loads, r.stdout.splitlines()):
        got[t["file"]] += t["text"]
    return {p: unicodedata.normalize("NFD", got[p].replace(" ", "")) for p in pngs}


def _crop(img: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(img.min(2) < 200)
    return img[max(ys.min() - 20, 0):ys.max() + 20, max(xs.min() - 20, 0):xs.max() + 20] if len(ys) else img


def _init(ckpt: str) -> None:
    try:
        _load(ckpt)
    except Exception as e:  # a worker that dies in init is started again forever, so report it per shard instead
        global _NET
        _NET = e


def _load(ckpt: str) -> None:
    global _NET, _NORM
    import torch
    import hw.model.write as W
    from hw.model.train import load_model
    torch.set_num_threads(1)
    W.OCR_TRIES = 1  # write_word then returns the first spelled try; this module does the OCR in batches
    _NET, meta = load_model(Path(ckpt))
    _NORM = meta["norm"]


def shard_items(k: int, words: list[str], keep: int, tries: int, write=None, pass_: int = 1,
                size: tuple | None = None) -> tuple[int, list[tuple], int]:
    """(k, kept (text, offsets, key) items, tries made) for one shard of words. Each pass uses new seeds.

    With size (model K): no OCR; a try is kept if it passes the spelling check and size_ok."""
    if write is None:
        from hw.model.write import write_word
        write = lambda w, seed: write_word(_NET, _NORM, w, 1.0, seed)
    kept, made = defaultdict(list), 0
    with tempfile.TemporaryDirectory() as d:
        for r in range(ROUNDS):
            cands = {}
            for i, w in enumerate(words):
                if len(kept[w]) >= keep:
                    continue
                for t in range(tries):
                    made += 1
                    seed = (pass_ - 1) * 10**9 + ((k * 1000 + i) * ROUNDS + r) * 100 + t
                    strokes, bad = write(w, seed)
                    if size is not None:
                        if not bad and strokes and size_ok(strokes, w, size) and len(kept[w]) < keep:
                            kept[w].append((w, to_offsets(strokes), f"self/{w}/{seed}"))
                        continue
                    if bad or looks_wrong(strokes, w):
                        continue
                    png = f"{d}/{i}_{r}_{t}.png"
                    cv2.imwrite(png, _crop(draw(strokes, pitch_px=80)))
                    cands[png] = (w, strokes, seed)
            if not cands:
                break
            for png, got in ocr_many(list(cands)).items():
                w, strokes, seed = cands[png]
                if got == unicodedata.normalize("NFD", w) and len(kept[w]) < keep:
                    kept[w].append((w, to_offsets(strokes), f"self/{w}/{seed}"))
    return k, [it for w in words for it in kept[w]], made


def _job(a):
    if isinstance(_NET, Exception):
        return a[0], None, f"worker init: {_NET!r}"
    try:
        return shard_items(*a)
    except Exception as e:  # one bad shard must not stop the run: it is tried again on the next start
        return a[0], None, repr(e)


def prep(ckpt: Path, words: list[str], out: Path, height: float, keep: int = 4, tries: int = 8, shard: int = 25,
         workers: int = 1, deadline: float | None = None, pass_: int = 1, log=print, size: tuple | None = None) -> dict:
    """Up to `keep` OCR-exact tries per word, in shard files under out.with_suffix(".d"), then all of them in `out`.

    Run it again to continue: shards already saved are skipped. Pass 2 and later write each word again with new seeds, into their own folder; `out` gets the tries of all passes. Stops starting work at `deadline` (epoch seconds).
    """
    parts = out.with_suffix(".d") if pass_ == 1 else out.with_name(f"{out.stem}.p{pass_}.d")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(k, words[s:s + shard], keep, tries, None, pass_, size) for k, s in enumerate(range(0, len(words), shard))
            if not (parts / f"{k:05d}.npz").exists()]
    log(f"{len(jobs)} shards to do, {workers} workers")
    t0, done, made, failed = time.time(), 0, 0, 0
    if jobs:
        with mp.get_context("spawn").Pool(workers, _init, (str(ckpt),)) as p:
            for k, items, n in p.imap_unordered(_job, jobs):
                if items is None:
                    failed += 1
                    log(f"shard {k} failed: {n}")
                else:
                    save(items, parts / f"{k:05d}.npz", height)
                    done, made = done + 1, made + n
                    if done % 10 == 0:
                        log(f"{done}/{len(jobs)} shards in {(time.time() - t0) / 60:.0f} min, {made} tries")
                if deadline and time.time() > deadline:
                    log("deadline: stopping")
                    p.terminate()
                    break
    items = [(i.text, i.offsets, i.key) for d in sorted(out.parent.glob(out.stem + "*.d"))
             for f in sorted(d.glob("*.npz")) for i in npz_items(f)]
    save(items, out, height)
    r = {"kept": len(items), "words": len({t for t, _, _ in items}), "shards_failed": failed}
    log(str(r))
    return r
