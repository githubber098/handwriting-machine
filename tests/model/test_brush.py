import io
import json
import os
import pickle
import zipfile

import numpy as np
import pytest

from hw.model.brush import items, load, prep
from hw.model.data import encode


def _drawing(xs, y0, height):
    """One stroke that goes up and down by `height` px, with the end flag on the last point."""
    d = np.array([[x, y0 + (height if i % 2 else 0), 0] for i, x in enumerate(xs)], float)
    d[-1, 2] = 1
    return d


def _brush(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, obj in files.items():
            z.writestr(name, obj if isinstance(obj, bytes) else pickle.dumps(obj))
    return path


def _fixture(tmp_path):
    a = _drawing(range(0, 100, 5), 40, 20)
    files = {"BRUSH/1/1": ["hi there", a, np.zeros((len(a), 8))],
             "BRUSH/1/1_resample20": ["hi there", a[::2], np.zeros((10, 8))],  # a resampled copy: not read
             "BRUSH/2/7": ["café", a, np.zeros((len(a), 4))],
             "BRUSH/.DS_Store": b"\x00"}
    return _brush(tmp_path / "brush.zip", files)


def _owner(tmp_path):
    """One owner word whose 10-90 percentile y range is 0.5 pitch."""
    pts = [{"x": 5 * i, "y": 30 + (30 if i % 2 else 0), "t": i, "p": 0.5} for i in range(20)]
    sample = {"prompt_id": "w1", "text": "the", "script": "roman", "kind": "word", "strokes": [pts],
              "canvas": {"w": 800, "h": 700}, "line_pitch": 60, "lines_y": [60, 120]}
    d = tmp_path / "sessions"
    d.mkdir()
    (d / "hw-session-ab.json").write_text(json.dumps({"version": 1, "session_id": "ab", "samples": [sample]}))
    return d


def test_load_reads_only_original_drawings(tmp_path):
    lines = load(_fixture(tmp_path))
    assert [(k, t) for k, t, _ in lines] == [("1/1", "hi there"), ("2/7", "café")]
    assert all(s.ndim == 2 and s.shape[1] == 2 for _, _, st in lines for s in st)


def test_load_refuses_code_in_a_pickle(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    src = _brush(tmp_path / "evil.zip", {"BRUSH/1/1": pickle.dumps(["x", Evil(), None])})
    with pytest.raises(pickle.UnpicklingError, match="system"):
        load(src)


def test_prep_scales_to_owner_units_and_skips_bad_lines(tmp_path):
    counts = prep(_fixture(tmp_path), tmp_path / "brush.npz", _owner(tmp_path))
    assert counts == {"lines": 1, "skipped_vocab": 1, "skipped_long": 0}
    [it] = items(tmp_path / "brush.npz")
    assert it.text == "hi there" and it.key == "brush/1/1" and encode(it.text) is not None
    ys = np.cumsum(it.offsets[:, 1])
    assert np.percentile(ys, 90) - np.percentile(ys, 10) == pytest.approx(0.5, abs=0.05)


def test_math_signs_are_in_vocab():
    assert len(encode("[a] = b < c > d $5 %")) == 20
