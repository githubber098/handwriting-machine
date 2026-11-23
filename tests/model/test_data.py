import json
from pathlib import Path

import numpy as np
import pytest

from hw.model.data import Item, VocabError, encode, owner_items, split

ROOT = Path(__file__).resolve().parents[2]


def _sample(pid, text, kind, strokes):
    pts = [[{"x": x, "y": y, "t": i, "p": 0.5} for i, (x, y) in enumerate(s)] for s in strokes]
    return {"prompt_id": pid, "text": text, "script": "roman", "kind": kind, "strokes": pts,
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
