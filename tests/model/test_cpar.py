import numpy as np

from hw.model.cpar import CLASSES, glyph_strokes, thin, trace


def _img(draw):
    im = np.zeros((128, 128), bool)
    draw(im)
    return im


def test_thin_makes_a_thick_bar_one_pixel_wide():
    sk = thin(_img(lambda im: im.__setitem__((slice(60, 68), slice(20, 100)), True)))
    assert sk.sum(0)[30:90].max() == 1 and sk[:, 30:90].any(0).all()


def test_headline_comes_last_and_strokes_go_left_to_right():
    def draw(im):
        im[20:24, 10:118] = True   # headline
        im[20:110, 30:34] = True   # left stem
        im[20:110, 90:94] = True   # right stem
    strokes = trace(_img(draw))
    head = strokes[-1]
    assert np.ptp(head[:, 0]) > 80 and np.ptp(head[:, 1]) < 6  # wide and flat
    stems = strokes[:-1]
    assert len(stems) == 2 and stems[0][:, 0].mean() < stems[1][:, 0].mean()
    assert all(s[0, 1] < s[-1, 1] for s in stems)  # stems are written top to bottom


def test_a_ring_is_one_stroke():
    yy, xx = np.mgrid[:128, :128]
    r = np.hypot(yy - 64, xx - 64)
    strokes = trace((r > 30) & (r < 36))
    assert len(strokes) == 1 and len(strokes[0]) > 50


def test_glyph_strokes_are_scaled_and_spaced_like_the_owner():
    def draw(im):
        im[20:24, 10:118] = True
        im[20:110, 60:64] = True
    strokes = glyph_strokes(_img(draw), height=0.283, step=0.0425)
    ys = np.concatenate(strokes)[:, 1]
    assert abs((np.percentile(ys, 90) - np.percentile(ys, 10)) - 0.283) < 0.03
    gaps = np.concatenate([np.hypot(*np.diff(s, axis=0).T) for s in strokes if len(s) > 1])
    assert abs(np.median(gaps) - 0.0425) < 0.01


def test_classes_cover_11_to_59():
    assert sorted(CLASSES) == list(range(11, 60)) and CLASSES[24] == "क" and CLASSES[59] == "ज्ञ"


def test_an_unreadable_scan_is_skipped(tmp_path):
    from hw.model.cpar import prep
    (tmp_path / "24").mkdir()
    (tmp_path / "24" / "bad.tiff").write_bytes(b"not an image")
    assert prep(tmp_path, tmp_path / "c.npz", 0.283, 0.0425) == {"glyphs": 0, "skipped": 1}


def test_owner_scale_is_the_median_word_height_and_point_step():
    from hw.model.cpar import owner_scale
    from hw.model.data import Item
    strokes = [np.array([[0, 0, 0], [0.04, 0.1, 0], [0.04, 0.1, 0], [0.04, 0.1, 1]])]
    h, step = owner_scale([Item("क", s, "k") for s in strokes])
    assert abs(step - np.hypot(0.04, 0.1)) < 1e-9 and h > 0


def test_a_matra_above_the_headline_does_not_hide_it():
    def draw(im):
        im[40:44, 10:118] = True   # headline
        im[40:110, 30:34] = True   # stem 1
        im[40:110, 90:94] = True   # stem 2
        im[8:40, 60:64] = True     # a matra stroke going up from the headline
    strokes = trace(_img(draw))
    head = strokes[-1]
    assert np.ptp(head[:, 0]) > 80 and np.ptp(head[:, 1]) < 6
    assert all(np.ptp(s[:, 0]) < 40 for s in strokes[:-1])  # the letters are apart once the headline is gone


def test_stems_join_the_headline_and_dots_are_kept():
    ink = np.zeros((128, 200), bool)
    ink[40:42, 20:180] = True    # headline
    ink[40:100, 60:62] = True    # stem under it
    ink[40:100, 140:142] = True  # stem under it
    ink[20:24, 100:104] = True   # anusvara dot above it
    strokes = trace(ink)
    head_y = 40.5
    stems = [s for s in strokes if np.ptp(s[:, 1]) > 30]
    assert len(stems) == 2 and all(abs(s[:, 1].min() - head_y) < 1.5 for s in stems)
    assert any(s[:, 1].max() < 30 for s in strokes)  # the dot


def test_the_i_matra_hook_comes_after_the_letter_under_it():
    import cv2
    ink = np.zeros((128, 200), np.uint8)
    ink[60:63, 10:190] = 1                                          # headline
    ink[60:120, 30:33] = 1                                          # ि stem
    ink[60:120, 60:63] = 1                                          # the letter under the hook
    cv2.ellipse(ink, (75, 60), (45, 30), 0, 180, 360, 1, 3)         # the hook: from the ि stem over the letter
    strokes = trace(ink.astype(bool))
    hook = min(range(len(strokes)), key=lambda i: strokes[i][:, 1].min())
    stems = sorted((i for i, s in enumerate(strokes) if np.ptp(s[:, 1]) > 40), key=lambda i: strokes[i][:, 0].mean())
    assert len(stems) == 2 and stems[0] < stems[1] < hook  # ि stem, then the letter, then the hook


def test_a_stem_is_its_own_stroke_and_no_stroke_goes_back():
    ink = np.zeros((128, 128), np.uint8)
    ink[20:110, 60:63] = 1   # a stem
    ink[95:98, 20:61] = 1    # a bar through it, low down
    ink[95:98, 63:100] = 1
    strokes = trace(ink.astype(bool))
    assert len(strokes) == 2  # the stem, then the bar in one piece (as the owner writes)
    for s in strokes:  # no pen path goes back over itself
        assert len({tuple(p) for p in np.round(s).astype(int)}) > 0.8 * len(s)
