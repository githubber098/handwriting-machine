"""Split text into the units that the model writes: letters for Roman, aksharas for Indic scripts."""
from typing import Literal

import regex

Script = Literal["roman", "devanagari", "kannada"]
SCRIPTS: tuple[Script, ...] = ("roman", "devanagari", "kannada")

VIRAMA = {"्": "devanagari", "್": "kannada"}
CONSONANTS = {
    "devanagari": [(0x0915, 0x0939), (0x0958, 0x095F), (0x0978, 0x097F)],
    "kannada": [(0x0C95, 0x0CB9), (0x0CDD, 0x0CDE)],
}


def script_of(ch: str) -> Script | None:
    o = ord(ch)
    if 0x0900 <= o <= 0x097F:
        return "devanagari"
    if 0x0C80 <= o <= 0x0CFF:
        return "kannada"
    if ch.isascii() and ch.isalnum():
        return "roman"
    return None


def _is_consonant(ch: str, script: str) -> bool:
    return any(a <= ord(ch) <= b for a, b in CONSONANTS.get(script, []))


def units(word: str) -> list[str]:
    out: list[str] = []
    for cluster in regex.findall(r"\X", word):
        # The newer Unicode conjunct rule covers Devanagari only, so merge after a virama here.
        prev = out[-1] if out else ""
        if prev and prev[-1] in VIRAMA and _is_consonant(cluster[0], VIRAMA[prev[-1]]):
            out[-1] = prev + cluster
        else:
            out.append(cluster)
    return out


def text_script(text: str) -> Script:
    """The one script of the letters in the text. Digits, spaces and punctuation do not count (Hindi spec 6).

    Text with no letters is Roman. Text with letters of two scripts is a ValueError.
    """
    found = {script_of(c) for c in text if not c.isdigit()} - {None}
    if len(found) > 1:
        raise ValueError(f"the text mixes scripts: {' and '.join(sorted(found, key=SCRIPTS.index))}")
    return found.pop() if found else "roman"
