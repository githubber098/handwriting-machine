"""Report which units, pairs and triplets have enough written samples (spec 5.1)."""
from collections import Counter

from hw.ngrams import count
from hw.sessions import Sample
from hw.units import Script

DEFAULT_TOP = {1: 10**9, 2: 300, 3: 200}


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
            wanted = [g for g, _ in counts[n].most_common(k)]
            missing = [g for g in wanted if have[n][g] < need]
            report[script][n] = {"covered": len(wanted) - len(missing), "total": len(wanted), "missing": missing}
    return report
