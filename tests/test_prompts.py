from collections import Counter

from hw.prompts import build_prompts

TEXT = "the cat sat on the mat. the hat is on the cat. " * 20


def test_kinds_and_ids():
    ps = build_prompts(TEXT, "roman", top_pairs=5, top_triplets=3, n_words=4, n_sentences=2)
    kinds = [p.kind for p in ps]
    assert {"unit", "number", "pair", "word", "sentence"} <= set(kinds)
    assert "triplet" not in kinds  # owner's decision: real words carry the triplets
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


def _p(t, kind="word"):
    from hw.prompts import Prompt
    return Prompt(f"roman-{kind}-{t}", t, "roman", kind)


def _targets(*grams):
    return {("roman", len(g), g) for g in grams}


def test_order_puts_most_new_coverage_per_letter_first():
    from hw.prompts import order_for_coverage
    t = _targets(("a",), ("b",), ("a", "b"))
    out = order_for_coverage([_p("ab"), _p("bab")], t, Counter())
    assert [p.text for p in out][0] == "ab"


def test_order_skips_targets_already_written_enough():
    from hw.prompts import order_for_coverage
    t = _targets(("a",), ("b",), ("a", "b"), ("c",))
    have = Counter({g: 3 for g in _targets(("a",), ("b",), ("a", "b"))})
    out = order_for_coverage([_p("ab"), _p("c")], t, have)
    assert [p.text for p in out] == ["c"]


def test_order_updates_after_each_pick():
    from hw.prompts import order_for_coverage
    t = _targets(("a",), ("b",), ("a", "b"), ("c",), ("d",), ("c", "d"))
    out = order_for_coverage([_p("ab"), _p("ab", "pair"), _p("cd")], t, Counter(), need=1)
    assert [p.text for p in out] == ["ab", "cd"]  # the second "ab" adds nothing once the first is written


def test_order_drops_prompts_that_add_nothing():
    from hw.prompts import order_for_coverage
    out = order_for_coverage([_p("x"), _p("y"), _p("ab")], _targets(("a",)), Counter())
    assert [p.text for p in out] == ["ab"]


def test_rare_words_are_not_word_prompts():
    ps = build_prompts(TEXT + " zqxv", "roman", top_pairs=5, top_triplets=3, n_words=50, n_sentences=0)
    words = {p.text for p in ps if p.kind == "word"}
    assert "zqxv" not in words and "cat" in words


def test_default_pool_has_every_common_word():
    from itertools import islice, product
    many = ["".join(w) for w in islice(product("abcdefghij", repeat=3), 450)]
    words = {p.text for p in build_prompts(" ".join(many * 3), "roman") if p.kind == "word"}
    assert words == set(many)  # the coverage order picks from all of them, so no fixed cap


def test_capital_prompts_ask_for_words_that_start_with_the_capital():
    from collections import Counter
    from hw.prompts import capital_prompts
    text = "the tree took two tall toys. Tom ran to the tree. a cat sat."
    ps = capital_prompts(text, "T", Counter({"T": 37}), need=40, done=set())
    assert len(ps) == 3 and all(p.text[0] == "T" and p.script == "roman" for p in ps)
    assert len({p.text for p in ps}) == 3 and len({p.id for p in ps}) == 3
    assert capital_prompts(text, "T", Counter({"T": 40}), need=40, done=set()) == []
    assert ps[0].text not in [p.text for p in capital_prompts(text, "T", Counter({"T": 37}), 40, {ps[0].id})]


def test_capital_letter_prompts_repeat_each_short_capital():
    from collections import Counter
    from hw.prompts import capital_letter_prompts
    ps = capital_letter_prompts(Counter({"A": 15, "Q": 3}), need=15, done=set())
    q = [p for p in ps if p.text[0] == "Q"]
    assert [p.text for p in q] == ["Q Q Q Q Q", "Q Q Q Q Q", "Q Q"]  # 12 missing, 5 per prompt
    assert not any(p.text[0] == "A" for p in ps) and len({p.id for p in ps}) == len(ps)
    again = capital_letter_prompts(Counter({"A": 15, "Q": 8}), need=15, done={q[0].id})
    assert [p.text for p in again if p.text[0] == "Q"] == ["Q Q Q Q Q", "Q Q"] and q[0].id not in {p.id for p in again}


def test_word_lines_put_five_words_on_one_screen():
    from hw.prompts import Prompt, word_lines
    ws = [Prompt(f"w{i}", f"क{i}", "devanagari", "word") for i in range(7)]
    num = Prompt("n", "४५", "devanagari", "number")
    out = word_lines(ws[:3] + [num] + ws[3:], "devanagari", per_line=5)
    assert [p.text for p in out] == ["क0 क1 क2 क3 क4", "४५", "क5 क6"]
    assert out[0].kind == "line" and out[0].id.startswith("devanagari-line-")
