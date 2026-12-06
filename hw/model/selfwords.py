"""Goal training data for model H: its own words that Apple Vision reads exactly (2026-12-06).

Model H writes common Hindi words with the OCR check. Only the words that OCR reads exactly, with a headline over almost all letters and no extra mark over it, are kept, after the
headline fix, so a finetune on them teaches the model letters that read correctly and a closed headline.
The legibility check words (top_words 2000 to 3000) and the sheet words are left out, so the check stays fair.
"""
import unicodedata
from pathlib import Path

from hw.model.fontwords import save, top_words
from hw.model.strokes import to_offsets
from hw.model.write import SHEET_WORDS_DEVA, draw, looks_wrong, ocr_text, write_word


def words_for(text: str, n: int) -> list[str]:
    """The n most common words of 3 or more letters (vowel signs do not count) and at most 10 characters, not in the legibility check or on the sheet.

    OCR passes almost every short word (99 of 100 tries of the top 50 words, bad drawings too), so they teach nothing.
    """
    top = top_words(text, 6000)
    check = set(top[2000:3000])
    return [w for w in top if sum(unicodedata.category(c) == "Lo" for c in w) >= 3 and len(w) <= 10 and w not in check and w not in SHEET_WORDS_DEVA][:n]


def prep(net, norm: list[float], words: list[str], out: Path, height: float, per: int = 2, bias: float = 1.0,
         log=print) -> dict:
    """Each word written `per` times; the tries that OCR reads exactly, saved in the BRUSH npz layout."""
    items, tried = [], 0
    for i, w in enumerate(words):
        for p in range(per):
            tried += 1
            strokes, _ = write_word(net, norm, w, bias, 7919 * i + p)
            if not looks_wrong(strokes, w) and ocr_text(draw(strokes, pitch_px=80)) == unicodedata.normalize("NFD", w):
                items.append((w, to_offsets(strokes), f"self/{w}/{p}"))
        if i % 50 == 49:
            log(f"{i + 1}/{len(words)} words: {len(items)} of {tried} tries read exactly")
            save(items, out, height)  # a stop keeps the words so far
    save(items, out, height)
    return {"kept": len(items), "tried": tried}
