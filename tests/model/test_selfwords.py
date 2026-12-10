import unicodedata

import numpy as np

import hw.model.selfwords as sw


def test_only_the_words_ocr_reads_exactly_are_kept(monkeypatch):
    stroke = [np.array([[0.0, 0.0], [0.3, 0.1]])]
    monkeypatch.setattr(sw, "looks_wrong", lambda s, w: False)
    want = {"कम": "कम", "नदी": unicodedata.normalize("NFD", "नदी")}
    seen = []

    def fake_ocr(pngs):  # only the first try of कम reads wrong
        seen.append(len(pngs))
        return {p: ("xx" if p.split("/")[-1] == "0_0_0.png" else want[cands_word(p)]) for p in pngs}

    words = ["कम", "नदी"]
    cands_word = lambda p: words[int(p.split("/")[-1].split("_")[0])]
    monkeypatch.setattr(sw, "ocr_many", fake_ocr)
    k, items, made = sw.shard_items(3, words, keep=2, tries=2, write=lambda w, seed: (stroke, False))
    assert k == 3 and [t for t, _, _ in items] == ["कम", "कम", "नदी", "नदी"]
    assert made == 6 and seen == [4, 2]  # round 2 only for the words still short of `keep`


def test_check_and_sheet_words_are_left_out():
    words = sw.words_for("समय समय समय काम में सरकार सरकार।", 10)
    assert words == ["सरकार"]  # not a sheet word (समय), not words of 1 or 2 letters (काम, में), not with a danda


def test_a_later_pass_uses_new_seeds(monkeypatch):
    stroke = [np.array([[0.0, 0.0], [0.3, 0.1]])]
    monkeypatch.setattr(sw, "looks_wrong", lambda s, w: False)
    monkeypatch.setattr(sw, "ocr_many", lambda pngs: {p: "" for p in pngs})
    seeds = {1: [], 2: []}
    for p in (1, 2):
        sw.shard_items(0, ["कम"], keep=1, tries=2, write=lambda w, s, p=p: (seeds[p].append(s), (stroke, False))[1], pass_=p)
    assert seeds[1] and not set(seeds[1]) & set(seeds[2])


def test_kannada_keeps_spelled_tries_of_the_owners_size_without_ocr(monkeypatch):
    monkeypatch.setattr(sw, "ocr_many", lambda p: (_ for _ in ()).throw(AssertionError("no OCR for Kannada")))
    good = [np.array([[0, 0], [0.3, 0.2]]), np.array([[0.4, 0], [0.6, 0.2]])]  # 0.6 wide, 0.2 high: 0.2 per akshara
    wide = [np.array([[0, 0], [3.0, 0.2]])]
    tries = iter([(good, True), (wide, False), (good, False)])  # misspelled, too wide, kept
    _, kept, made = sw.shard_items(0, ["ಮನೆಯ"], 1, 3, write=lambda w, s: next(tries), size=(0.1, 0.4, 0.2))
    assert made == 3 and len(kept) == 1 and kept[0][0] == "ಮನೆಯ"


def test_kannada_self_words_have_3_or_more_aksharas():
    words = sw.words_for_kannada("ಮನೆ ಮನೆ ಕನ್ನಡ ಕನ್ನಡ ಬರೆದನು ನಮ್ಮ", 10)
    assert words == ["ಬರೆದನು"]  # ಕನ್ನಡ is a sheet word; ಮನೆ and ನಮ್ಮ have 2 aksharas
