from hw.prompts import build_prompts

TEXT = "the cat sat on the mat. the hat is on the cat. " * 20


def test_kinds_and_ids():
    ps = build_prompts(TEXT, "roman", top_pairs=5, top_triplets=3, n_words=4, n_sentences=2)
    kinds = [p.kind for p in ps]
    assert {"unit", "number", "pair", "triplet", "word", "sentence"} <= set(kinds)
    assert "free" not in kinds  # free text has no transcript, so no model can learn from it
    assert len({p.id for p in ps}) == len(ps)


def test_roman_has_capitals_and_digits():
    texts = {p.text for p in build_prompts(TEXT, "roman", n_words=2, n_sentences=1)}
    assert {"A", "z", "7"} <= texts


def test_kannada_has_native_digits():
    ps = build_prompts("ಕನ್ನಡ ನಾಡು " * 30, "kannada", n_words=2, n_sentences=0)
    assert "೭" in {p.text for p in ps if p.kind == "number"}


def test_greedy_word_adds_new_coverage():
    ps = build_prompts(TEXT, "roman", top_pairs=5, top_triplets=3, n_words=2, n_sentences=0)
    words = [p.text for p in ps if p.kind == "word"]
    assert words[0] != words[1]


def test_same_seed_same_output():
    assert build_prompts(TEXT, "roman") == build_prompts(TEXT, "roman")


def test_sentences_are_clean():
    text = '"quoted words are here now." (the bracket text is here). a clean line of words here.' * 3
    ps = build_prompts(text, "roman", n_words=0, n_sentences=5)
    assert [p.text for p in ps if p.kind == "sentence"] == ["a clean line of words here"]


def test_ids_depend_on_text_not_position():
    a = {p.text: p.id for p in build_prompts(TEXT, "roman", n_words=3, n_sentences=0)}
    b = {p.text: p.id for p in build_prompts("zebra " * 10 + TEXT, "roman", n_words=3, n_sentences=0)}
    assert a["the"] == b["the"]


def test_repeated_text_gets_distinct_ids():
    ps = build_prompts("1 2 3 " * 50, "roman", n_words=0, n_sentences=0)
    assert len({p.id for p in ps}) == len(ps)
