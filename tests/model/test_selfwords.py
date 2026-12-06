import unicodedata

import numpy as np

import hw.model.selfwords as sw
from hw.model.brush import items as npz_items


def test_only_the_words_ocr_reads_exactly_are_kept(tmp_path, monkeypatch):
    stroke = [np.array([[0.0, 0.0], [0.3, 0.1]])]
    monkeypatch.setattr(sw, "write_word", lambda *a, **k: (stroke, False))
    reads = iter(["कम", "xx", unicodedata.normalize("NFD", "नदी"), ""])
    monkeypatch.setattr(sw, "ocr_text", lambda img: next(reads))
    r = sw.prep(None, [0, 0, 1, 1], ["कम", "नदी"], tmp_path / "s.npz", 0.3, per=2, log=lambda m: None)
    assert r == {"kept": 2, "tried": 4}
    assert [i.text for i in npz_items(tmp_path / "s.npz")] == ["कम", "नदी"]


def test_check_and_sheet_words_are_left_out():
    words = sw.words_for("समय समय समय काम में सरकार", 10)
    assert words == ["सरकार"]  # not a sheet word (समय), not words of 1 or 2 letters (काम, में)
