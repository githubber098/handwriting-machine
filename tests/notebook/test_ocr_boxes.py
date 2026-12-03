import numpy as np

from hw.notebook.ocr_boxes import words_from_tokens

P = 50  # pitch in px


def _ink():
    return np.zeros((300, 600), bool)


def _tok(text, x, y, w, h=40):
    return {"text": text, "box": [x, y, w, h]}


def test_close_words_get_their_own_boxes():
    ink = _ink()
    ink[100:130, 50:150] = True
    ink[100:130, 155:260] = True  # 5 px apart: far below any gap rule
    out = words_from_tokens(ink, [_tok("राम", 40, 95, 118), _tok("के", 150, 95, 120)], P)
    assert [(w["text"], w["x"], w["x"] + w["w"]) for w in out] == [("राम", 50, 150), ("के", 155, 260)]


def test_a_matra_above_the_headline_joins_its_word():
    ink = _ink()
    ink[100:130, 50:150] = True
    ink[85:95, 90:100] = True  # a small mark above the headline, near the ruled line above
    out = words_from_tokens(ink, [_tok("में", 45, 95, 110)], P)
    assert len(out) == 1 and out[0]["y"] == 85 and out[0]["h"] == 45


def test_a_danda_token_joins_the_word_before_it():
    ink = _ink()
    ink[100:130, 50:150] = True
    ink[100:130, 160:164] = True
    out = words_from_tokens(ink, [_tok("था", 45, 95, 108), _tok("।", 156, 95, 10)], P)
    assert [(w["text"], w["x"] + w["w"]) for w in out] == [("था।", 164)]


def test_ink_with_no_word_is_kept_and_marked_unsure():
    ink = _ink()
    ink[100:130, 50:150] = True
    ink[200:240, 300:340] = True  # on no OCR line
    out = words_from_tokens(ink, [_tok("राम", 45, 95, 110)], P)
    assert len(out) == 2 and out[1]["text"] == "" and out[1]["unsure"] is True


def test_two_words_joined_by_ink_are_cut_at_the_thinnest_column():
    ink = _ink()
    ink[100:130, 50:150] = True
    ink[100:102, 150:170] = True  # a thin headline touches the next word
    ink[100:130, 170:270] = True
    out = words_from_tokens(ink, [_tok("राम", 45, 95, 112), _tok("के", 158, 95, 115)], P)
    assert len(out) == 2 and 145 <= out[0]["x"] + out[0]["w"] <= 172 and 148 <= out[1]["x"] <= 172


def test_dust_is_ignored():
    ink = _ink()
    ink[100:130, 50:150] = True
    ink[250, 500] = True
    assert len(words_from_tokens(ink, [_tok("राम", 45, 95, 110)], P)) == 1


def test_ink_touching_the_next_line_is_cut_at_the_ruled_line():
    ink = _ink()
    ink[100:130, 50:150] = True   # line 1 word
    ink[130:152, 100:104] = True  # a stroke that runs down into the word below
    ink[150:180, 50:150] = True   # line 2 word, its headline on the ruled line at y 150
    out = words_from_tokens(ink, [_tok("राम", 45, 95, 110), _tok("के", 45, 147, 110)], P, ruled_ys=[100, 150])
    assert len(out) == 2 and out[0]["y"] + out[0]["h"] <= 152 and out[1]["y"] >= 148


def test_a_descender_mark_stays_with_the_line_above():
    ink = _ink()
    ink[60:90, 50:150] = True     # line 1 word
    ink[93:105, 60:70] = True     # a small mark under it (the end of a ु), inside line 1's OCR box
    ink[110:140, 50:150] = True   # line 2 word, just below the mark
    out = words_from_tokens(ink, [_tok("कु", 45, 55, 110, 52), _tok("के", 45, 108, 110, 36)], P)
    assert out[0]["y"] + out[0]["h"] == 105 and out[1]["y"] == 110
