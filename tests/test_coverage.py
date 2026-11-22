from collections import Counter

from hw.coverage import coverage
from hw.sessions import Sample


def _s(text):
    return Sample("s", text, text, "roman", "word", [[{}]], {}, 80, [])


def test_pair_covered_after_need_samples():
    counts = {"roman": {1: Counter(), 2: Counter({("i", "n"): 9, ("o", "n"): 5}), 3: Counter()}}
    r = coverage([_s("in"), _s("tin"), _s("pin")], counts, top={2: 2}, need=3)
    assert r["roman"][2] == {"covered": 1, "total": 2, "missing": [("o", "n")]}
