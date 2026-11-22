"""Count units, pairs and triplets of units in a text, per script."""
from collections import Counter

import regex

from hw.units import Script, script_of, units

JOINERS = {"\u200c", "\u200d"}


def words_of(text: str, script: Script) -> list[str]:
    tokens = regex.findall(r"[\p{L}\p{M}\p{N}\u200c\u200d]+", text)
    words = [t for t in tokens if all(c in JOINERS or script_of(c) == script for c in t)]
    # shortcut: Roman is counted in lowercase; capitals get their own unit prompts.
    return [w.lower() for w in words] if script == "roman" else words


def ngrams(us: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(us[i:i + n]) for i in range(len(us) - n + 1)]


def count(text: str, script: Script) -> dict[int, Counter]:
    out = {1: Counter(), 2: Counter(), 3: Counter()}
    for w in words_of(text, script):
        us = units(w)
        for n in out:
            out[n].update(ngrams(us, n))
    return out
