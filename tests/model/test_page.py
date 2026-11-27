import numpy as np
import pytest

from hw.model.page import ABOVE_Y, FIRST_LINE, LINE_WIDTH, LINES, NEAT_OFFSET, Edit, layout, tokens
from hw.model.render import Style, Word


def style(**kw):
    base = dict(thickness=np.array([0.05]), gap=np.array([0.5]), baseline_offset=np.array([0.0]),
                ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0, left_margin=np.array([0.0]), right_end=np.array([0.2, 0.8]),
                drift_slope=np.array([0.0]))
    return Style(**(base | kw))


def box(w=1.0):
    """A w-wide word with its left ink at x = 0 and its baseline at y = 0, drawn with a zero-width pen."""
    return Word([np.array([[0, 0], [w, 0], [w, -0.5], [0, -0.5], [0, 0]], float)], [0.0])


def left(w): return np.concatenate(w.strokes)[:, 0].min()
def right(w): return np.concatenate(w.strokes)[:, 0].max()
def base(w): return np.concatenate(w.strokes)[:, 1].max() - FIRST_LINE  # 0 is the first writing line


def lines_of(page):
    out = {}
    for w in page:
        out.setdefault(round(base(w)), []).append(w)
    return out


def test_words_wrap_before_the_right_edge():
    [page] = layout([box() for _ in range(100)], style(), np.random.default_rng(0))
    for ws in lines_of(page).values():
        ws.sort(key=left)
        assert all(right(w) <= LINE_WIDTH - 0.2 + 1e-9 for w in ws[1:])
    assert len(lines_of(page)) > 1


def test_text_flows_onto_a_second_page():
    words = []
    for _ in range(40):
        words += [box(), None]
    pages = layout(words, style(), np.random.default_rng(0))
    # The top ruled line stays empty, as on the owner's full notebook pages.
    assert len(pages) == 2 and len(pages[0]) == LINES - FIRST_LINE
    assert base(pages[0][0]) + FIRST_LINE == pytest.approx(1.0) and base(pages[1][0]) == pytest.approx(0.0)


def test_word_wider_than_a_line_gets_its_own_line():
    [page] = layout([box(), box(30.0), box()], style(), np.random.default_rng(0))
    assert sorted(round(base(w)) for w in page) == [0, 1, 2]


def test_blank_line_leaves_a_line_empty():
    assert tokens("a b\n\nc") == ["a", "b", None, None, "c"]
    [page] = layout([box(), box(), None, None, box()], style(), np.random.default_rng(0))
    assert [round(base(w)) for w in page] == [0, 0, 2]


def test_neat_mode_narrows_gaps_and_offsets():
    s = style(gap=np.array([0.2, 0.8]), baseline_offset=np.array([-0.2, 0.0, 0.1]))
    gaps = {}
    for neat in (False, True):
        [page] = layout([box() for _ in range(15)], s, np.random.default_rng(1), neat=neat)
        page.sort(key=left)
        gaps[neat] = np.diff([left(w) for w in page]) - 1.0
        if neat:
            assert all(abs(base(w)) <= NEAT_OFFSET + 1e-9 for w in page)
    assert np.std(gaps[True]) == pytest.approx(np.std(gaps[False]) / 2)


def test_edit_writes_above_the_struck_run():
    [page] = layout([box(), Edit([box(2.0)], [box(1.0)]), box()], style(), np.random.default_rng(0))
    struck, above = page[1], page[2]
    assert left(above) == pytest.approx(left(struck)) and base(above) == pytest.approx(ABOVE_Y)
    [page] = layout([box(), Edit([box(2.0)], [box(1.5), box(1.5)])], style(), np.random.default_rng(0))
    struck, first, second = page[1], page[2], page[3]
    assert base(first) == pytest.approx(ABOVE_Y)
    assert base(second) == pytest.approx(0.0) and left(second) > right(struck)


def test_tight_edit_puts_the_next_word_close():
    [page] = layout([Edit([box()], [], tight=True), box()], style(), np.random.default_rng(0))
    assert left(page[1]) - right(page[0]) == pytest.approx(0.1)


def test_drift_tilts_a_line():
    [page] = layout([box() for _ in range(17)], style(drift_slope=np.array([0.02])), np.random.default_rng(0))
    line = sorted(lines_of(page)[0], key=left)
    expect = 0.02 * ((left(line[-1]) + right(line[-1])) / 2 - (left(line[0]) + right(line[0])) / 2)
    assert base(line[-1]) - base(line[0]) == pytest.approx(expect)
    assert expect > 0.02 * LINE_WIDTH * 0.8


def test_trailing_newlines_open_no_empty_page():
    assert tokens("a\nb\n\n") == ["a", None, "b"]
    words = []
    for t in tokens("\n".join(["w"] * (LINES - FIRST_LINE)) + "\n"):
        words.append(None if t is None else box())
    assert len(layout(words, style(), np.random.default_rng(0))) == 1


def test_word_above_stays_on_the_page():
    items = [box() for _ in range(15)] + [Edit([box(1.0)], [box(4.0)])]
    [page] = layout(items, style(), np.random.default_rng(0))
    assert right(page[16]) <= LINE_WIDTH and base(page[16]) == pytest.approx(ABOVE_Y)


def test_one_cut_crosses_all_struck_words():
    # The owner strikes a run of words with one cut (2026-11-26).
    [page] = layout([box(), Edit([box(), box(), box()], [], shape="single"), box()], style(), np.random.default_rng(0))
    words, cut = page[1:4], page[4]
    assert len(cut.strokes) == 1
    assert left(cut) < left(words[0]) and right(cut) > right(words[-1])
    assert -0.5 <= base(cut) <= 0.0  # through the letters of its own line


def test_a_run_of_struck_words_gets_a_single_cut():
    # Two cuts across a run of words looked wrong (owner, 2026-11-26).
    for shape in ("double", "z"):
        [page] = layout([Edit([box(), box()], [], shape=shape)], style(), np.random.default_rng(0))
        assert len(page[2].strokes) == 1 and len(page[2].strokes[0]) == 14  # one hand-drawn line, not a z


def test_next_word_follows_a_cut_closely_but_apart():
    # Owner (2026-11-27): after a struck word with nothing above, the next word comes a tiny bit after
    # the cut line: no whole word gap, and not joined to the cut.
    from hw.model.page import CUT_GAP
    for seed in range(10):
        [page] = layout([box(), Edit([box()], [], shape="single"), box()], style(gap=np.array([0.8])),
                        np.random.default_rng(seed))
        cut, nxt = page[2], page[3]
        assert left(nxt) - right(cut) == pytest.approx(CUT_GAP)
        assert left(nxt) - right(page[1]) < 0.8


def test_cut_does_not_reach_the_word_before():
    for seed in range(20):
        [page] = layout([box(), Edit([box()], [], shape="single")], style(gap=np.array([0.2])), np.random.default_rng(seed))
        assert left(page[2]) >= right(page[0]) + 0.05 - 1e-9
