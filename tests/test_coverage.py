from collections import Counter

from hw.coverage import coverage
from hw.sessions import Sample


def _s(text):
    return Sample("s", text, text, "roman", "word", [[{}]], {}, 80, [])


def test_pair_covered_after_need_samples():
    counts = {"roman": {1: Counter(), 2: Counter({("i", "n"): 9, ("o", "n"): 5}), 3: Counter()}}
    r = coverage([_s("in"), _s("tin"), _s("pin")], counts, top={2: 2}, need=3)
    assert r["roman"][2] == {"covered": 1, "total": 2, "missing": [("o", "n")]}


def test_devanagari_units_stop_at_90_percent_of_text_plus_digits():
    from hw.coverage import wanted
    units = Counter({("क",): 80, ("म",): 15, ("ष",): 5})
    got = wanted({1: units}, 1, 10**9, "devanagari")
    assert got[:2] == [("क",), ("म",)] and ("ष",) not in got
    assert ("४",) in got and len(got) == 12  # the digits ०-९ are always wanted


def test_roman_units_keep_every_letter():
    from hw.coverage import wanted
    units = Counter({("e",): 95, ("q",): 1})
    assert wanted({1: units}, 1, 10**9, "roman") == [("e",), ("q",)]
