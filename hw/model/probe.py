"""Find the aksharas model H still spells wrong, so the owner writes only those (owner, 2026-12-01)."""
from collections import Counter
from typing import Callable

from hw.ngrams import words_of
from hw.units import Script, units

PER_UNIT = 3  # test words per akshara
MIN_FAIL = 2  # failed test words that make an akshara weak; one failure can be bad luck


def probe_words(text: str, script: Script, targets: list[tuple], per_unit: int = PER_UNIT) -> dict[tuple, list[str]]:
    """The most common corpus words that hold each target akshara."""
    out: dict[tuple, list[str]] = {u: [] for u in targets}
    for w, _ in Counter(words_of(text, script)).most_common():
        for u in {(x,) for x in units(w)}:
            if u in out and len(out[u]) < per_unit:
                out[u].append(w)
    return out


def probe(words_by_unit: dict[tuple, list[str]], spelled: Callable[[str], bool]) -> dict[tuple, list[bool]]:
    """For each akshara, whether model H spelled each of its test words right. Each word is written once."""
    cache: dict[str, bool] = {}

    def ok(w: str) -> bool:
        if w not in cache:
            cache[w] = spelled(w)
        return cache[w]
    return {u: [ok(w) for w in ws] for u, ws in words_by_unit.items()}


def weak_units(results: dict[tuple, list[bool]], min_fail: int = MIN_FAIL) -> list[tuple]:
    """Aksharas with at least `min_fail` failed words (or all of them, when there are fewer)."""
    return [u for u, oks in results.items() if oks.count(False) >= min(min_fail, len(oks))]
