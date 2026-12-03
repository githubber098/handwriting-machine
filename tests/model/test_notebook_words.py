import numpy as np

from hw.model.notebook_words import word_items

PITCH = 40


def _label(words):
    return {"script": "devanagari", "checked": True, "pitch": PITCH, "words": words}


def _ink():
    ink = np.zeros((200, 400), bool)
    ink[50:52, 20:120] = True   # headline
    ink[50:80, 40:42] = True    # stem
    ink[50:80, 100:102] = True  # stem
    return ink


def _box(**kw):
    return {"x": 15, "y": 45, "w": 110, "h": 40, "strike": None, "text": "राम", **kw}


def test_a_checked_word_becomes_an_item_at_the_owner_scale():
    items = word_items(_label([_box()]), _ink(), "p", height=0.283, step=0.0425)
    assert [(t, k) for t, _, k in items] == [("राम", "notebook/p/0")]
    off = items[0][1]
    ys = np.cumsum(off[:, 1])
    assert abs((np.percentile(ys, 90) - np.percentile(ys, 10)) - 0.283) < 0.05
    assert off[-1, 2] == 1  # the last point ends a stroke


def test_struck_empty_and_unwritable_words_are_skipped():
    words = [_box(strike="single"), _box(text=""), _box(text="Ans2)"), _box()]
    assert [k for _, _, k in word_items(_label(words), _ink(), "p", 0.283, 0.0425)] == ["notebook/p/3"]


def test_unchecked_and_other_script_pages_give_nothing():
    assert word_items({**_label([_box()]), "checked": False}, _ink(), "p", 0.283, 0.0425) == []
    assert word_items({**_label([_box()]), "script": "roman"}, _ink(), "p", 0.283, 0.0425) == []
