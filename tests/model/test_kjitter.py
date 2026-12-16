import numpy as np

from hw.model.kprep import drop_specks, jitter, rare_cover


def test_jitter_keeps_shape_and_changes_points():
    s = [np.column_stack([np.linspace(0, 3, 30), np.sin(np.linspace(0, 6, 30))]), np.array([[1.0, -1.0], [1.2, -1.1]])]
    j = jitter(s, np.random.default_rng(1))
    assert [len(a) for a in j] == [30, 2]
    assert not np.allclose(j[0], s[0])
    assert np.abs(np.concatenate(j) - np.concatenate(s)).max() < 1.0  # about a word height at most


def test_drop_specks_drops_far_dot_only():
    body = np.column_stack([np.linspace(0, 3, 30), np.sin(np.linspace(0, 6, 30))])
    near = np.array([[1.0, -1.1], [1.05, -1.1]])
    far = np.array([[9.0, 5.0], [9.1, 5.0]])
    out = drop_specks([body, near, far])
    assert len(out) == 2 and out[1] is near


def test_drop_specks_drops_a_far_dash_but_keeps_a_far_letter():
    body = np.column_stack([np.linspace(0, 3, 30), np.sin(np.linspace(0, 6, 30))])
    dash = np.array([[-3.0, -3.0], [-1.6, -3.0]])  # a ruled-line dash: far, and shorter than the word is high
    big = np.column_stack([np.linspace(6, 9, 30), np.sin(np.linspace(0, 6, 30))])  # a letter after a wide gap
    out = drop_specks([body, dash, big])
    assert len(out) == 2 and out[1] is big


def test_rare_cover_keeps_font_words_only_for_seldom_aksharas():
    from types import SimpleNamespace as N
    others = [N(text="ಮನೆ")] * 3
    fonts = [N(text="ಮನೆ"), N(text="ಹಣ್ಣು"), N(text="ಹಣ್ಣು"), N(text="ಹಣ್ಣು"), N(text="ಮನೆ")]
    keep = rare_cover(fonts, others, need=2)
    assert [k.text for k in keep] == ["ಹಣ್ಣು", "ಹಣ್ಣು"]
