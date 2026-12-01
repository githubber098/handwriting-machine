"""Report which units, pairs and triplets have enough written samples (spec 5.1)."""
from collections import Counter

from hw.ngrams import count
from hw.prompts import NATIVE_DIGITS
from hw.sessions import Sample
from hw.units import Script

DEFAULT_TOP = {1: 10**9, 2: 300, 3: 200}
# Owner, 2026-12-01: only the most common aksharas that make 90% of Hindi text. Raise it if model H needs more.
UNIT_SHARE = {"devanagari": 0.90}


def wanted(counts: dict[int, Counter], n: int, k: int, script: Script) -> list[tuple]:
    """The k most common grams; for a script in UNIT_SHARE, units stop at that share of all uses, plus its digits."""
    share = UNIT_SHARE.get(script, 1.0) if n == 1 else 1.0
    out, total, run = [], sum(counts[n].values()), 0
    for g, v in counts[n].most_common(k):
        if run >= share * total:
            break
        out.append(g)
        run += v
    if n == 1 and script in UNIT_SHARE:  # digits are rare in text, but any page can hold them
        out += [(d,) for d in NATIVE_DIGITS[script] if (d,) not in out]
    return out


def written(samples: list[Sample], script: Script) -> dict[int, Counter]:
    """How many times the owner wrote each unit, pair and triplet of one script."""
    have = {n: Counter() for n in (1, 2, 3)}
    for s in samples:
        if s.script == script and s.kind != "free":  # free text has no known transcript
            c = count(s.text, script)
            for n in have:
                have[n].update(c[n])
    return have


def coverage(samples: list[Sample], corpus_counts: dict[Script, dict[int, Counter]],
             top: dict[int, int] = DEFAULT_TOP, need: int = 3) -> dict[Script, dict[int, dict]]:
    report: dict[Script, dict[int, dict]] = {}
    for script, counts in corpus_counts.items():
        have = written(samples, script)
        report[script] = {}
        for n, k in top.items():
            want = wanted(counts, n, k, script)
            missing = [g for g in want if have[n][g] < need]
            report[script][n] = {"covered": len(want) - len(missing), "total": len(want), "missing": missing}
    return report
