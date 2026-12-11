import json
from pathlib import Path

import numpy as np
import pytest

from hw.model.data import DEVA_VOCAB, VOCAB, VOCABS, Item, VocabError, encode, owner_items, split
from hw.units import script_of

ROOT = Path(__file__).resolve().parents[2]


def _sample(pid, text, kind, strokes, script="roman"):
    pts = [[{"x": x, "y": y, "t": i, "p": 0.5} for i, (x, y) in enumerate(s)] for s in strokes]
    return {"prompt_id": pid, "text": text, "script": script, "kind": kind, "strokes": pts,
            "canvas": {"w": 800, "h": 700}, "line_pitch": 60, "lines_y": [60, 120, 180]}


def test_unknown_char_is_named():
    with pytest.raises(VocabError, match="é"):
        encode("café")


def test_encode_has_no_padding_index():
    assert 0 not in encode("Hello, 42!").tolist()


def test_owner_items_skip_free_and_two_line_samples(tmp_path):
    samples = [_sample("w1", "the", "word", [[(10, 30), (40, 30)]]),
               _sample("f1", "anything", "free", [[(10, 30), (40, 30)]]),
               _sample("s1", "a long sentence", "sentence", [[(10, 30), (40, 30)], [(10, 150), (40, 150)]])]
    (tmp_path / "hw-session-ab.json").write_text(json.dumps({"version": 1, "session_id": "ab", "samples": samples}))
    items = owner_items(tmp_path)
    assert [i.text for i in items] == ["the"] and items[0].key == "w1"
    assert abs(np.abs(items[0].offsets[:, :2]).max() - 0.5) < 1e-6  # 30 px at pitch 60 is 0.5


def test_split_by_prompt():
    items = [Item("a", np.zeros((1, 3), np.float32), k) for k in [f"p{i}" for i in range(40)] * 3]
    tr, va = split(items, 0.3)
    assert va and tr and not {i.key for i in tr} & {i.key for i in va}
    assert [i.key for i in split(items, 0.3)[1]] == [i.key for i in va]  # the same split every run


def test_all_owner_texts_encode():
    folder = ROOT / "data/sessions"
    if not folder.exists():
        pytest.skip("no owner sessions on this machine")
    for i in owner_items(folder):
        encode(i.text)


def test_devanagari_encode():
    ids = encode("किताब।", "devanagari")
    assert len(ids) == 6 and ids.min() >= 1


def test_devanagari_rejects_other_letters():
    with pytest.raises(VocabError, match="ؤ"):
        encode("कؤ", "devanagari")


def test_roman_vocab_unchanged():
    assert VOCABS["roman"] is VOCAB
    assert encode("ab").tolist() == [VOCAB.index("a") + 1, VOCAB.index("b") + 1]


def test_owner_items_by_script(tmp_path):
    samples = [_sample("w1", "home", "word", [[(10, 30), (40, 30)]]),
               _sample("h1", "घर", "word", [[(10, 30), (40, 30)]], "devanagari")]
    (tmp_path / "hw-session-ab.json").write_text(json.dumps({"version": 1, "session_id": "ab", "samples": samples}))
    assert [i.text for i in owner_items(tmp_path, "devanagari")] == ["घर"]
    assert [i.text for i in owner_items(tmp_path)] == ["home"]


def test_corpus_letters_are_in_vocab():
    f = ROOT / "data/corpus/devanagari.txt"
    if not f.exists():
        pytest.skip("no Hindi corpus on this machine")
    chars = [c for c in f.read_text(encoding="utf-8") if script_of(c) == "devanagari"]
    assert sum(c in DEVA_VOCAB for c in chars) / len(chars) > 0.999


def test_joined_letters_are_one_token():
    from hw.model.data import JOINED, OLD_DEVA_VOCAB, spans
    assert len(encode("रक्षा", "devanagari")) == 3  # र, क्ष, ा
    assert len(encode("रक्षा", "devanagari", joined=False)) == 5
    assert encode("रक्षा", "devanagari", joined=False).max() <= len(OLD_DEVA_VOCAB)  # an old model's ids stay the same
    assert [(a, b) for _, a, b in spans("पत्र ", "devanagari")] == [(0, 1), (1, 4), (4, 5)]
    assert len(encode("abc")) == 3 and all(k in DEVA_VOCAB for k in JOINED.values())


def test_kannada_tokens_follow_the_owners_drawing_order():
    from hw.model.data import ARKA, KAN_VOCAB, OTTU, encode, spans
    toks = lambda w: [t for t, _, _ in spans(w, "kannada")]
    assert toks("ಮತ್ತು") == ["ಮ", "ತ", "ು", OTTU["ತ"]]  # the vowel sign before the ottu
    assert toks("ಪೂರ್ವ") == ["ಪ", "ೂ", "ವ", ARKA]  # the arkavattu after its base
    assert toks("ಕರ್ನಾಟಕ") == ["ಕ", "ನ", "ಾ", ARKA, "ಟ", "ಕ"]
    assert toks("ಸ್ವಾತಂತ್ರ್ಯ") == ["ಸ", "ಾ", OTTU["ವ"], "ತ", "ಂ", "ತ", OTTU["ರ"], OTTU["ಯ"]]
    assert toks("ಕ್") == ["ಕ", "್"]  # a final virama is a mark of its own
    assert sorted(a for _, a, b in spans("ಸ್ವಾತಂತ್ರ್ಯ", "kannada") for a in range(a, b)) == list(range(11))
    ids = encode("ಮತ್ತು", "kannada")
    assert len(ids) == 4 and ids.max() <= len(KAN_VOCAB)


def test_i_first_puts_the_i_sign_before_its_akshara():
    from hw.model.data import spans
    from hw.model.data import I_HOOK, REPH
    order = lambda w: [t for t, _, _ in spans(w, "devanagari", True, "first")]  # noqa: E731
    assert order("महिला") == ["म", "ि", "ह", "ल", "ा"]
    assert order("व्यक्ति") == ["व", "्", "य", "ि", "क", "्", "त"]
    assert [t for t, _, _ in spans("महिला", "devanagari")] == ["म", "ह", "ि", "ल", "ा"]  # old checkpoints
    assert [t for t, _, _ in spans("व्यक्ति", "devanagari", True, "split")] == ["व", "्", "य", "ि", "क", "्", "त", I_HOOK]
    assert [t for t, _, _ in spans("धर्म", "devanagari", True, "split")] == ["ध", "म", REPH]
    assert [t for t, _, _ in spans("पूर्वी", "devanagari", True, "split")] == ["प", "ू", "व", "ी", REPH]
