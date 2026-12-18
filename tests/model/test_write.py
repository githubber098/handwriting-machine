import json

import numpy as np
import pytest
import torch

from hw.model.data import VOCAB, VocabError
from hw.model.net import Synthesis
from hw.model.render import Style
from hw.model.write import MAX_POINTS_PER_CHAR, SHEET_WORDS, draw, generate, sheet_words

NORM = [0.0, 0.0, 1.0, 1.0]
torch.manual_seed(0)
NET = Synthesis(len(VOCAB) + 1, hidden=8, k=2, m=2)  # untrained
STYLE = Style(thickness=np.array([0.06, 0.08]), gap=np.array([0.5, 0.9]), baseline_offset=np.array([-0.1, 0.0]),
              ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0)


def test_generation_always_ends():
    off = generate(NET, NORM, "hello", seed=0)
    assert 1 <= len(off) <= MAX_POINTS_PER_CHAR * 5
    assert off.shape[1] == 3 and off[-1, 2] == 1  # the last point ends a stroke


def test_same_seed_same_path():
    assert np.array_equal(generate(NET, NORM, "ab", seed=3), generate(NET, NORM, "ab", seed=3))


def test_unknown_char_stops_before_generation():
    with pytest.raises(VocabError, match="₹"):
        generate(NET, NORM, "₹5")


def test_draw_puts_ink_where_the_path_is():
    img = draw([np.array([[0, 0], [1, 0]], float)], pitch_px=50, thick_px=4)
    blue = (img[:, :, 0] > 120) & (img[:, :, 2] < 80)
    assert 45 <= blue.any(axis=0).sum() <= 60


def test_draw_keeps_dots():
    img = draw([np.array([[0, 0], [1, 0]], float), np.array([[0.5, -0.5]], float)], pitch_px=50)
    blue = (img[:, :, 0] > 120) & (img[:, :, 2] < 80)
    rows = np.flatnonzero(blue.any(axis=1))
    assert rows.max() - rows.min() > 20  # the dot is drawn 25 px above the line


def test_sheet_words_are_not_owner_prompts(tmp_path):
    s = {"prompt_id": "w", "text": f"x {SHEET_WORDS[0]}", "script": "roman", "kind": "sentence",
         "strokes": [[{"x": 1, "y": 1, "t": 0}]], "line_pitch": 60, "lines_y": [60]}
    (tmp_path / "hw-session-a.json").write_text(json.dumps({"version": 1, "session_id": "a", "samples": [s]}))
    words = sheet_words(tmp_path)
    assert len(words) == 20 and SHEET_WORDS[0] not in words


def test_default_pen_is_0_3_mm_on_a_7_5_mm_line_gap():
    from hw.model.write import GAP_MM, PEN_MM
    assert PEN_MM == 0.3
    img = draw([np.array([[0, 0], [2, 0]], float)], pitch_px=312)  # one straight stroke; a thin pen needs enough pixels
    width_px = ((img[:, img.shape[1] // 2, 2] < 100)).sum()  # ink rows across the middle of the stroke
    assert width_px / 312 * GAP_MM == pytest.approx(PEN_MM, rel=0.1)



def test_line_gaps_vary_but_repeat_with_the_seed():
    from hw.model.write import write_line
    words = write_line(NET, NORM, "ab cd ef gh ij", 1.0, 0, STYLE)
    gaps = [np.concatenate(r.strokes)[:, 0].min() - np.concatenate(l.strokes)[:, 0].max() for l, r in zip(words, words[1:])]
    assert len(words) == 5 and len(set(np.round(gaps, 4))) > 1
    again = write_line(NET, NORM, "ab cd ef gh ij", 1.0, 0, STYLE)
    assert all(np.array_equal(a, b) for w, v in zip(words, again) for a, b in zip(w.strokes, v.strokes))


def test_stray_dots_are_removed_but_real_dots_stay():
    from hw.model.write import drop_stray_dots
    line, dot = np.array([[0, 0], [0.5, 0]], float), np.array([[0.3, -0.3]], float)
    assert len(drop_stray_dots([line, dot], "an")) == 1
    assert len(drop_stray_dots([line, dot], "in")) == 2
    assert len(drop_stray_dots([line, dot, dot + 0.5, dot + 1], "hi.")) == 3  # i-dot and full stop
    assert len(drop_stray_dots([line, np.array([[0, 0], [0, 0.05]])], "an")) == 2  # a short i-stem stays
    assert len(drop_stray_dots([dot], "-")) == 1  # a short hyphen is never removed to nothing


def test_line_keeps_vocab_check():
    from hw.model.write import write_line
    with pytest.raises(VocabError, match="₹"):
        write_line(NET, NORM, "pay ₹5", 1.0, 0, STYLE)


def test_trailing_marks_after_the_last_letter_are_removed():
    from hw.model.write import drop_stray_dots
    s_ = np.array([[0, 0], [0.2, -0.15]], float)  # a letter
    stem, mark = np.array([[-0.2, 0], [-0.2, -0.05]], float), np.array([[0.3, -0.05], [0.33, -0.05]], float)
    assert len(drop_stray_dots([stem, s_, mark], "is")) == 2  # the mark after "s" goes
    i_stem, i_dot = np.array([[0.3, 0], [0.3, -0.05]], float), np.array([[0.3, -0.12], [0.32, -0.12]], float)
    assert len(drop_stray_dots([s_, i_stem, i_dot], "hi")) == 3  # a final "i" keeps its stem and dot
    assert len(drop_stray_dots([s_, mark, mark + [0.1, 0]], "we.")) == 2  # one full stop, one stray


def test_each_word_is_generated_with_a_trailing_space(monkeypatch):
    import hw.model.write as w
    seen = []
    real = w.generate
    monkeypatch.setattr(w, "generate", lambda net, norm, text, *a: seen.append(text) or real(net, norm, text, *a))
    w.write_line(NET, NORM, "to go", 1.0, 0, STYLE)
    assert seen == ["to ", "go "]  # the stop point falls after the space, so the last letter is finished


def test_write_word_finishes_the_last_letter_and_drops_stray_dots(monkeypatch):
    import hw.model.write as w
    seen = []
    real = w.generate
    monkeypatch.setattr(w, "generate", lambda net, norm, text, *a: seen.append(text) or real(net, norm, text, *a))
    strokes, hit_limit = w.write_word(NET, NORM, "go", 1.0, 0)
    assert seen == ["go "] and strokes and isinstance(hit_limit, bool)


def test_final_j_and_hyphen_keep_their_marks():
    from hw.model.write import drop_stray_dots
    letter = np.array([[0, 0], [0.2, -0.15]], float)
    mark = np.array([[0.3, -0.05], [0.33, -0.05]], float)
    assert len(drop_stray_dots([letter, mark], "Raj")) == 2
    assert len(drop_stray_dots([letter, mark], "a-")) == 2


def test_a_started_next_word_after_the_space_is_removed():
    from hw.model.write import drop_next_word
    a = np.array([[-0.12, 0], [0.13, 0.1]], float)
    dot = np.array([[0.0, -0.2]], float)
    start = np.array([[1.77, -0.1], [1.93, -0.03]], float)  # run 9: the model began a new word after "a "
    assert [len(s) for s in drop_next_word([a, dot, start, dot])] == [2, 1]
    near = np.array([[0.3, 0], [0.5, 0.1]], float)  # a letter after a short pen lift stays
    assert len(drop_next_word([a, near])) == 2


def test_marks_before_the_first_letter_are_removed():
    # The owner found a stray dot before "came" (2026-11-26); a first "i" or a quote keeps its marks.
    from hw.model.write import drop_stray_dots
    c_ = np.array([[0, 0], [0.2, -0.15]], float)  # a letter
    mark = np.array([[-0.3, -0.05], [-0.27, -0.05]], float)
    assert len(drop_stray_dots([mark, c_], "came")) == 1
    i_stem, i_dot = np.array([[-0.2, 0], [-0.2, -0.05]], float), np.array([[-0.2, -0.12], [-0.18, -0.12]], float)
    assert len(drop_stray_dots([i_stem, i_dot, c_], "in")) == 3
    assert len(drop_stray_dots([mark, c_], "'cause")) == 2


def test_each_word_gets_its_own_slant(monkeypatch):
    # Notebook slant spread is 4.8 degrees, model A's own is 3.7 (2026-11-27): each word adds a random slant.
    import hw.model.write as w
    stem = [np.array([[0.0, 0.0], [0.0, -0.5]])]  # one upright stroke, 0.5 pitch tall
    monkeypatch.setattr(w, "write_word", lambda *a, **k: (stem, False))
    rng = np.random.default_rng(0)
    tops = [w.make_word(NET, NORM, "l", 1.0, 0, STYLE, rng).strokes[0] for _ in range(200)]
    leans = [float(s[1, 0] - s[0, 0]) for s in tops]  # positive leans right
    deg = np.degrees(np.arctan(np.array(leans) / 0.5))
    assert 2.0 <= np.std(deg) <= 4.0


def test_spelled_ok():
    from hw.model.write import spelled_ok
    assert spelled_ok([0, 0, 1, 2, 2, 3, 4], 4)
    assert not spelled_ok([0, 2, 3, 4], 4)        # skipped 1
    assert not spelled_ok([0, 1, 2, 1, 2, 3], 4)  # went back: a repeat
    assert not spelled_ok([0, 1, 2], 4)           # stopped early
    assert spelled_ok([0, 1, 0, 1, 2, 3, 4, 5], 5, "विकास")  # the ि stem first, then the letter
    assert not spelled_ok([0, 2, 3, 4, 5], 5, "विकास")       # skipped ि: a missing i-matra
    assert not spelled_ok([0, 1, 2, 3, 2, 3, 4, 5], 5, "विकास")  # went back from का: a repeat


def test_roman_write_word_does_not_retry(monkeypatch):
    import hw.model.write as w
    calls = []
    real = w.generate
    monkeypatch.setattr(w, "generate", lambda *a, **k: calls.append(k) or real(*a, **k))
    w.write_word(NET, NORM, "go", 1.0, 0)
    assert calls == [{}]  # once, with no trace


def _hindi_net():
    from hw.model.data import VOCABS
    torch.manual_seed(0)
    net = Synthesis(len(VOCABS["devanagari"]) + 1, hidden=8, k=2, m=2)
    net.script = "devanagari"
    return net


def test_hindi_word_is_written_again_until_spelled(monkeypatch):
    import hw.model.write as w
    real, traces = w.generate, iter([[0, 2], [0, 1, 2]])  # the first try skips a character

    def fake(*a, trace=None, **k):
        trace.extend(next(traces))
        return real(*a, **k)
    monkeypatch.setattr(w, "generate", fake)
    monkeypatch.setattr(w, "OCR_TRIES", 1)
    _, flawed = w.write_word(_hindi_net(), NORM, "घर", 1.0, 0)  # 2 characters: घ र
    assert flawed is False


def test_hindi_word_that_never_passes_is_flagged(monkeypatch):
    import hw.model.write as w
    real = w.generate

    def fake(*a, trace=None, **k):
        trace.extend([0, 5])
        return real(*a, **k)
    monkeypatch.setattr(w, "generate", fake)
    monkeypatch.setattr(w, "OCR_TRIES", 1)
    _, flawed = w.write_word(_hindi_net(), NORM, "घर", 1.0, 0)
    assert flawed is True


def test_hindi_word_is_written_again_until_ocr_reads_it(monkeypatch):
    import hw.model.write as w
    reads = iter(["गर", "घ", "घर", "घर"])
    calls = []
    monkeypatch.setattr(w, "ocr_text", lambda img: calls.append(1) or next(reads))
    monkeypatch.setattr(w, "looks_wrong", lambda strokes, word: False)  # an untrained net's shape faults are not tested here
    w.write_word(_hindi_net(), NORM, "घर", 1.0, 0)
    assert len(calls) == 3  # stops at the first exact read


def test_hindi_word_keeps_the_first_try_without_ocr(monkeypatch):
    import hw.model.write as w
    calls = []
    monkeypatch.setattr(w, "ocr_text", lambda img: calls.append(1) or None)
    w.write_word(_hindi_net(), NORM, "घर", 1.0, 0)
    assert calls == [1]


def test_hindi_generate_encodes_devanagari():
    trace = []
    off = generate(_hindi_net(), NORM, "घर ", seed=0, trace=trace)
    assert len(off) and len(trace) == len(off)


def test_sheet_words_devanagari(tmp_path):
    from hw.units import text_script
    ws = sheet_words(tmp_path, "devanagari")
    assert len(ws) == 20 and all(text_script(w) == "devanagari" for w in ws)


def test_loose_headline_piece_goes_and_the_headline_reaches_the_first_letter():
    from hw.model.write import fit_headline
    letter = np.array([[0.0, 0.0], [0.0, 0.6], [0.2, 0.6]])
    letter2 = letter + [0.5, 0]
    head = np.array([[0.8, 0.0], [0.1, 0.0]])  # drawn right to left, starts after the first letter
    loose = np.array([[-0.6, 0.01], [-0.1, 0.0]])  # left of the first letter
    out = fit_headline([letter, letter2, head, loose])
    assert len(out) == 3 and out[2][:, 0].min() == 0.0 and out[2][:, 0].max() == 0.8
    moved = fit_headline([letter, letter2, loose])  # no other headline: the loose piece moves over the letters
    assert len(moved) == 3 and np.isclose(moved[2][:, 0].min(), 0.0)
    assert fit_headline([letter, head]) == [letter, head]  # nothing loose: no change
    assert fit_headline([head]) == [head]  # no letters: nothing to fit


def test_a_tick_at_the_end_of_a_loose_dash_does_not_count_as_a_letter():
    from hw.model.write import drop_stray_dots, fit_headline
    pa = np.array([[0.0, 0.0], [0.0, 0.18], [0.16, 0.18]])  # the strokes of "पर" from model H, 2026-12-06
    ra = np.array([[0.28, 0.0], [0.33, 0.18], [0.39, 0.0]])
    head = np.column_stack([np.linspace(0.5, -0.27, 10), np.full(10, -0.02)])
    tick = np.array([[-0.27, 0.05], [-0.23, 0.06]])
    out = drop_stray_dots(fit_headline([pa, ra, head, tick]), "पर", "devanagari")
    assert len(out) == 3 and min(s[:, 0].min() for s in out) >= -0.05


def test_a_short_dash_end_does_not_count_as_a_letter():
    from hw.model.write import drop_stray_dots, fit_headline
    u = np.array([[-0.09, 0.0], [0.05, 0.1], [-0.05, 0.27]])  # "उसका" from model H, 2026-12-06
    sa = np.array([[0.17, 0.04], [0.26, 0.29]])
    head = np.column_stack([np.linspace(0.97, 0.47, 8), np.full(8, 0.02)])
    dash = np.column_stack([np.linspace(0.30, -0.31, 7), np.full(7, 0.05)])
    end = np.column_stack([np.linspace(-0.30, -0.16, 4), np.full(4, 0.06)])
    out = drop_stray_dots(fit_headline([u, sa, head, dash, end]), "उसका", "devanagari")
    assert min(s[:, 0].min() for s in out) >= -0.15


def test_headline_cover_is_the_share_of_letters_under_a_headline():
    from hw.model.write import headline_cover
    letter = np.array([[0.0, 0.0], [0.0, 0.3]])
    letters = [letter, letter + [0.5, 0], letter + [1.0, 0]]
    full = np.column_stack([np.linspace(0, 1, 10), np.zeros(10)])
    half = np.column_stack([np.linspace(0.5, 1, 10), np.zeros(10)])
    assert headline_cover(letters + [full]) == 1.0
    assert 0.45 < headline_cover(letters + [half]) < 0.55
    assert headline_cover(letters) == 0.0


def test_a_letter_that_sticks_up_over_the_headline_is_an_extra_mark():
    from hw.model.write import extra_marks
    head = np.column_stack([np.linspace(-0.08, 0.62, 10), np.full(10, 0.06)])
    e_sign = np.array([[0.45, 0.0], [0.52, -0.10]])  # the े of "उनके"
    u_low = np.array([[0.0, 0.07], [0.03, 0.24]])
    u_high = np.array([[0.0, 0.0], [0.03, 0.24]])  # 0.06 over the headline: reads like a second े
    assert extra_marks([u_low, e_sign, head], "उनके") == 0
    assert extra_marks([u_high, e_sign, head], "उनके") == 1


def test_close_headline_runs_the_headline_over_all_the_letters():
    from hw.model.write import close_headline, headline_cover
    stem = np.array([[0.0, 0.0], [0.0, 0.3]])
    letter = np.array([[0.3, 0.05], [0.35, 0.3], [0.5, 0.1]])
    head = np.array([[0.25, 0.0], [0.5, 0.0]])  # starts after the first stem
    out = close_headline([stem, letter, head])
    assert headline_cover([stem, letter, head]) < 0.75 and headline_cover(out) == 1.0
    assert out[2][0, 0] == 0.0 and out[2][0, 1] == 0.0 and len(out) == 3
    full = np.array([[0.0, 0.0], [0.5, 0.0]])
    assert np.array_equal(close_headline([stem, letter, full])[2], full)  # a full headline stays the same


def test_kannada_word_is_checked_in_token_order(monkeypatch):
    import hw.model.write as w
    from hw.model.data import VOCABS
    torch.manual_seed(0)
    net = Synthesis(len(VOCABS["kannada"]) + 1, hidden=8, k=2, m=2)
    net.script = "kannada"
    real, traces = w.generate, iter([[0, 1, 3], [0, 1, 2, 3, 4]])  # ಮತ್ತು is 4 tokens; the first try skips one

    def fake(*a, trace=None, **k):
        trace.extend(next(traces))
        return real(*a, **k)
    monkeypatch.setattr(w, "generate", fake)
    monkeypatch.setattr(w, "kannada_shape", lambda: (float("inf"), ()))  # no shape check: no real files in tests
    strokes, flawed = w.write_word(net, NORM, "ಮತ್ತು", 1.0, 0)
    assert flawed is False and strokes
    assert w.sheet_words(__import__("pathlib").Path("missing"), "kannada")[0] == "ಮನೆ"


def test_join_headline_makes_one_line_with_gaps():
    from hw.model.write import join_headline
    letters = [np.array([[x, 0.0], [x, 0.3]]) for x in (0.0, 0.2, 0.4)]
    pieces = [np.array([[0.0, 0.0], [0.15, 0.02]]), np.array([[0.12, -0.03], [0.3, -0.01]]), np.array([[0.28, 0.01], [0.4, 0.0]])]
    out = join_headline(letters + pieces)
    assert len(out) == 4 and out[-1][0, 0] == 0.0 and abs(out[-1][-1, 0] - 0.4) < 1e-6
    out = join_headline(letters + pieces, [(0.1, 0.25)])
    heads = out[3:]
    assert len(heads) == 2 and heads[0][:, 0].max() <= 0.1 and heads[1][:, 0].min() >= 0.25


def test_stray_stem_before_the_first_letter():
    from hw.model.write import stray_stem
    stem = np.array([[0.0, 0.0], [0.01, 0.25]])
    pa = np.array([[0.1, 0.0], [0.2, 0.2], [0.25, 0.0], [0.25, 0.3]])
    assert stray_stem([stem, pa], "परिवार") and not stray_stem([pa, pa + [0.2, 0]], "परिवार")
    assert not stray_stem([stem, pa], "किताब")  # a ि stem comes first


def test_stems_count_upright_runs_once():
    from hw.model.write import stems
    down_up = np.array([[0.0, 0.0], [0.0, 0.3], [0.005, 0.0]])  # down and back up the same stem
    other = np.array([[0.2, 0.0], [0.2, 0.3]])
    flat = np.array([[0.0, 0.0], [0.3, 0.0]])
    assert len(stems([down_up, other, flat])) == 2


def test_hook_fault_when_the_hook_ends_between_stems():
    from hw.model.write import hook_fault
    head = np.array([[0.0, 0.0], [0.4, 0.0]])
    stems_ = [np.array([[x, 0.0], [x, 0.3]]) for x in (0.0, 0.2, 0.4)]
    on = np.array([[0.0, -0.02], [0.05, -0.08], [0.1, -0.1], [0.15, -0.08], [0.2, -0.02]])  # from the ि stem over to the next stem
    off = np.array([[0.1, -0.02], [0.12, -0.08], [0.15, -0.1], [0.18, -0.08], [0.2, -0.02]])  # starts halfway between stems
    assert not hook_fault([head, *stems_, on], "मिल") and hook_fault([head, *stems_, off], "मिल")


def test_la_fault_when_the_humps_stay_low():
    from hw.model.write import la_fault
    head = np.array([[0.0, 0.0], [0.4, 0.0]])
    stem = np.array([[0.25, 0.0], [0.25, 0.3]])
    tall = np.array([[0.02, 0.2], [0.07, 0.12], [0.12, 0.25], [0.17, 0.12], [0.22, 0.2]])  # humps reach 0.6 of the way up
    low = np.array([[0.02, 0.3], [0.07, 0.26], [0.12, 0.3], [0.17, 0.26], [0.22, 0.3]])  # flat enough to look like a headline
    assert not la_fault([head, tall, stem], "लहर") and la_fault([head, low, stem], "लहर")
    assert not la_fault([head, low, stem], "कमल")  # only a word-start ल is checked


def test_kannada_word_is_written_again_until_its_shape_passes(monkeypatch):
    import hw.model.kshape as ks
    import hw.model.write as w
    from hw.model.data import VOCABS
    torch.manual_seed(0)
    net = Synthesis(len(VOCABS["kannada"]) + 1, hidden=8, k=2, m=2)
    net.script = "kannada"
    real, n = w.generate, []

    def fake(*a, trace=None, **k):
        trace.extend([0, 1, 2, 3])
        n.append(1)
        return real(*a, **k)
    dist = iter([5.0, 4.0, 1.0, 0.5])
    monkeypatch.setattr(w, "generate", fake)
    monkeypatch.setattr(w, "kannada_shape", lambda: (2.0, ("font.ttf",)))
    monkeypatch.setattr(ks, "distance", lambda *a: next(dist))
    strokes, flawed = w.write_word(net, NORM, "ಮತ್ತು", 1.0, 0)
    assert len(n) == 3 and flawed is False  # the third try (1.0) is under the limit (2.0)


def test_strokes_begun_after_the_word_are_dropped():
    from hw.model.write import drop_after_word
    off = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 1], [2, 0, 0], [1, 0, 1]], float)
    assert len(drop_after_word(off, [0, 0, 1, 2, 3, 3], 3)) == 4  # the third stroke starts on the space (token 3)
    assert len(drop_after_word(off, [0, 0, 1, 2, 2, 3], 3)) == 6  # a stroke that ends there is the word's own
    assert len(drop_after_word(off, [0, 1], 3)) == 6  # no trace for each step: nothing is cut
    back = off.copy()
    back[4, 0] = -3  # the late stroke starts inside the word, as the hook of ಧ does
    assert len(drop_after_word(back, [0, 0, 1, 2, 3, 3], 3)) == 6
