from hw.ngrams import ngrams, count


def test_ngrams_of_inconsistent():
    us = list("incon")
    assert ngrams(us, 2) == [("i", "n"), ("n", "c"), ("c", "o"), ("o", "n")]
    assert ("c", "o", "n") in ngrams(us, 3)


def test_count_does_not_cross_words():
    c = count("ab cd", "roman")
    assert ("b", "c") not in c[2] and c[2][("a", "b")] == 1


def test_count_ignores_other_script_words():
    c = count("भारत India भारत", "devanagari")
    assert sum(c[1].values()) == 6 and ("I",) not in c[1]  # भा, र, त twice
