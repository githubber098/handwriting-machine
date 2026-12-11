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
# One id for each joined letter: as क + ् + ष, model H drew 2 points for ष against 14 in भाषा (2026-12-09).
# New ids go at the end, so a model from before keeps its ids (load_model reads its vocab size).
JOINED = {"क्ष": "\ue000", "ज्ञ": "\ue001", "त्र": "\ue002", "श्र": "\ue003"}
OLD_DEVA_VOCAB = DEVA_VOCAB
DEVA_VOCAB += "".join(JOINED.values())
# The ि hook: with i_order "split", ि is the stem before its akshara and I_HOOK the hook after it, the pen order
# (2026-12-11: with ि alone before its akshara, model H dropped the hook in व्यक्ति and परिवार).
I_HOOK = "\ue004"
DEVA_VOCAB += I_HOOK
# The reph (र् over the next letter): Unicode puts it first, the pen draws it after the akshara (the owner, and the
# tracer, which puts marks over the headline after the letter under them). With i_order "split" it is one token there.
REPH = "\ue005"
DEVA_VOCAB += REPH
DEVA_SIGNS = set("ािीुूृॄेैोौॅॉ")  # vowel signs drawn with their akshara
# Model K (Kannada spec 2). The owner draws an akshara as: base letter, vowel sign, ottu, arkavattu (2026-12-10:
# ಮತ್ತು is ತ, ು, then the ottu; ಪೂರ್ವ is ವ, then the arkavattu). Unicode stores the ottu and ರ್ first, so model K
# reads each akshara in drawing order, with one token per ottu (an ottu is a shape of its own) and one for the arkavattu.
KAN_CONSONANTS = "".join(chr(c) for c in range(0x0C95, 0x0CBA) if unicodedata.name(chr(c), "")) + "ೞ"
KAN_CHARS = " !\"'(),-./0123456789:;?" + "".join(
    chr(c) for c in range(0x0C80, 0x0CF4) if unicodedata.name(chr(c), "")) + "\u200c\u200d"
OTTU = {c: chr(0xE100 + i) for i, c in enumerate(KAN_CONSONANTS)}
ARKA = "\ue180"
KAN_VOCAB = KAN_CHARS + "".join(OTTU.values()) + ARKA
KAN_SIGNS = {c for c in KAN_CHARS if unicodedata.category(c) in ("Mn", "Mc") and c not in "ಂಃ್"}
VOCABS = {"roman": VOCAB, "devanagari": DEVA_VOCAB, "kannada": KAN_VOCAB}
TWO_LINES = 1.6  # a sample taller than this (in pitch) covers 2 lines, and its line split is not known


class VocabError(ValueError):
    pass


def kannada_spans(text: str) -> list[tuple[str, int, int]]:
    """(token, start, end) in drawing order: per akshara the base letter, vowel signs, ottus, arkavattu, then ಂ ಃ.

    The ends are places in text, so they do not always grow: ಮತ್ತು gives ಮ, ತ, ು, ottu-ತ."""
    out, i, n = [], 0, len(text)

    def ottu_at(k):
        return text[k:k + 1] == "್" and text[k + 1:k + 2] in OTTU
    while i < n:
        arka = None
        if text[i] == "ರ" and ottu_at(i + 1):  # ರ್ + consonant: the ರ is the arkavattu over the next letter
            arka, i = (ARKA, i, i + 2), i + 2
        if text[i] not in OTTU:  # not a consonant (after ರ್ there is always one)
            out.append((text[i], i, i + 1))
            i += 1
            continue
        base, i = (text[i], i, i + 1), i + 1
        ottus, signs, marks = [], [], []
        while ottu_at(i):
            ottus.append((OTTU[text[i + 1]], i, i + 2))
            i += 2
        while i < n and (text[i] in KAN_SIGNS or text[i] == "್"):
            signs.append((text[i], i, i + 1))
            i += 1
        while i < n and text[i] in "ಂಃ":
            marks.append((text[i], i, i + 1))
            i += 1
        out += [base] + signs + ottus + ([arka] if arka else []) + marks
    return out


def spans(text: str, script: str = "roman", joined: bool = True, i_order: str = "") -> list[tuple[str, int, int]]:
    """(token, start, end) in text: each joined letter (JOINED) is one token, every other character is one.

    i_order "first": a ि token goes before its akshara (मि: ि, म), the order the pen draws the stem. The attention
    only moves forward, so with ि after म a model cannot draw the ि stem first, as the owner, the fonts and the
    scans do: it learned to leave out the stem or to share the stem before it (2026-12-11). i_order "split": ि
    before the akshara for the stem, and I_HOOK in the place of ि for the hook (मि: ि, म, I_HOOK).
    """
    if script == "kannada":
        return kannada_spans(text)
    out, i = [], 0
    while i < len(text):
        k = next((k for k in JOINED if text.startswith(k, i)), None) if script == "devanagari" and joined else None
        out.append((JOINED[k], i, i + len(k)) if k else (text[i], i, i + 1))
        i = out[-1][2]
    if i_order == "split" and script == "devanagari":
        is_cons = lambda t: "क" <= t <= "ह" or "\u0958" <= t <= "\u095f" or t in JOINED.values()  # noqa: E731
        j = 0
        while j < len(out) - 2:
            if out[j][0] == "र" and out[j + 1][0] == "्" and is_cons(out[j + 2][0]):
                m = j + 2  # the akshara: consonants joined by ्, a nukta, then its vowel signs
                while True:
                    if m + 1 < len(out) and out[m + 1][0] == "़":
                        m += 1
                    if m + 2 < len(out) and out[m + 1][0] == "्" and is_cons(out[m + 2][0]):
                        m += 2
                    else:
                        break
                while m + 1 < len(out) and out[m + 1][0] in DEVA_SIGNS:
                    m += 1
                out.insert(m + 1, (REPH, out[j][1], out[j + 1][2]))
                del out[j:j + 2]
            j += 1
    if i_order and script == "devanagari":
        for j, (t, _, _) in enumerate(out):
            if t != "ि" or j == 0:
                continue
            k = j - 1
            if out[k][0] == "़" and k > 0:
                k -= 1
            while k >= 2 and out[k - 1][0] == "्":  # half letters before it: क्ति is ि, क, ्, त
                k -= 2
                if out[k][0] == "़" and k > 0:
                    k -= 1
            if i_order == "split":
                out[j] = (I_HOOK, out[j][1], out[j][2])
                out.insert(k, ("ि", out[j][1], out[j][2]))
            else:
                out.insert(k, out.pop(j))
    return out


def encode(text: str, script: str = "roman", joined: bool = True, i_order: str = "") -> np.ndarray:
    """Token ids from 1; 0 is padding. joined=False: the ids of a model H from before JOINED."""
    vocab = VOCABS[script]
    bad = sorted({c for c in text if c not in vocab})
    if bad:
        model = {"roman": "model A", "devanagari": "model H"}.get(script, "model K")
        raise VocabError(f"{model} cannot write these characters: {' '.join(bad)}")
    return np.array([vocab.index(t) + 1 for t, _, _ in spans(text, script, joined, i_order)], np.int64)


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
