from hw.model.probe import probe, probe_words, weak_units


def test_probe_words_takes_the_most_common_words_for_each_akshara():
    text = "राम राम राम घर घर मरा"
    got = probe_words(text, "devanagari", [("र",), ("रा",)], per_unit=2)
    assert got[("र",)] == ["घर"] and got[("रा",)] == ["राम", "मरा"]


def test_probe_tests_each_word_once():
    calls = []
    results = probe({("र",): ["घर", "राम"], ("घ",): ["घर"]}, lambda w: calls.append(w) or w != "घर")
    assert results == {("र",): [False, True], ("घ",): [False]} and sorted(calls) == ["घर", "राम"]


def test_an_akshara_is_weak_after_two_failed_words():
    results = {("क",): [False, True, True], ("ख",): [False, False, True], ("ग",): [False]}
    assert weak_units(results) == [("ख",), ("ग",)]
