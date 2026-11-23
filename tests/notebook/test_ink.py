import cv2

from hw.notebook.ink import ink_mask, propose_words
from hw.notebook.page import find_ruled_lines
from tests.notebook import synth


def _words_on_line(line, xs, **kw):
    out = []
    for x in xs:
        ink, base = synth.word(**kw)
        out.append((line, x, ink, base, 0))
    return out


def test_ruled_lines_are_not_ink():
    img = synth.page()
    assert ink_mask(img, find_ruled_lines(img, "p")).sum() == 0


def test_ink_crossing_ruled_line_stays_whole():
    ink, base = synth.word(n_letters=1, letter_w=0)  # one vertical stroke
    img = synth.page(words=[(2, 200, ink, base, 12)])  # baseline 12 px below the line: the stroke crosses it
    mask = ink_mask(img, find_ruled_lines(img, "p"))
    n, _ = cv2.connectedComponents(mask.astype("uint8"))
    assert n - 1 == 1


def test_proposes_one_box_per_word():
    ink, _ = synth.word()
    xs = [100 + i * (ink.shape[1] + 30) for i in range(4)]  # word gaps of about 0.5 pitch
    img = synth.page(words=_words_on_line(2, xs))
    r = find_ruled_lines(img, "p")
    boxes = propose_words(ink_mask(img, r), r)
    assert len(boxes) == 4
    cols = ink.any(axis=0).nonzero()[0]  # the ink bounding box, without the drawing's padding
    for b, x in zip(boxes, xs):
        assert b.x <= x + cols[0] and b.x + b.w >= x + cols[-1]


def test_word_on_second_line_is_separate():
    img = synth.page(words=_words_on_line(2, [100, 300]) + _words_on_line(3, [100]))
    r = find_ruled_lines(img, "p")
    boxes = propose_words(ink_mask(img, r), r)
    assert len(boxes) == 3
    assert all(b.h < r.pitch for b in boxes)


def test_wide_letter_gaps_stay_one_word():
    # The owner's letter gaps reach 0.3 line spacing; word gaps start near 0.4 (measured on real pages).
    ink, base = synth.word(n_letters=4, letter_gap=22)  # 18 px of white = 0.3 pitch between letters
    img = synth.page(words=[(2, 100, ink, base, 0)])
    r = find_ruled_lines(img, "p")
    assert len(propose_words(ink_mask(img, r), r)) == 1


def test_descender_touching_the_next_line_keeps_two_words():
    upper, ub = synth.word(desc=40)  # its descender reaches down into the next text line
    lower, lb = synth.word(asc=20)
    img = synth.page(words=[(2, 100, upper, ub, 0), (3, 100, lower, lb, 0)])
    r = find_ruled_lines(img, "p")
    boxes = propose_words(ink_mask(img, r), r)
    assert len(boxes) == 2
    assert all(b.h < 1.5 * r.pitch for b in boxes)  # no box spans the two text lines
    # Limit: a descender that touches the word below stays one piece with that word after the cut,
    # so its tail goes into the lower box. A descender that touches nothing goes to its own word:
    tail, tb = synth.word(desc=40)
    alone = synth.page(words=[(2, 100, tail, tb, 0)])
    ra = find_ruled_lines(alone, "p")
    (box,) = propose_words(ink_mask(alone, ra), ra)
    assert box.y + box.h > ra.ys[2] + 30  # the whole descender is in the word's box
