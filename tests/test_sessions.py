import json

import pytest

from hw.sessions import SessionError, load_sessions


def _write(p, sid, samples, version=1):
    p.write_text(json.dumps({"version": version, "session_id": sid, "created": "x", "device": "ipad", "samples": samples}), encoding="utf-8")


S = {"prompt_id": "roman-word-0", "text": "in", "script": "roman", "kind": "word",
     "canvas": {"w": 10, "h": 10}, "line_pitch": 80, "lines_y": [5],
     "strokes": [[{"x": 0, "y": 0, "t": 0, "p": 0.5}]]}


def test_duplicate_session_counted_once(tmp_path):
    _write(tmp_path / "hw-session-a.json", "a", [S])
    _write(tmp_path / "hw-session-a (1).json", "a", [S])
    assert len(load_sessions(tmp_path)) == 1


def test_bad_session_names_file(tmp_path):
    _write(tmp_path / "hw-session-b.json", "b", [{**S, "strokes": []}])
    with pytest.raises(SessionError, match=r"hw-session-b\.json.*sample 0"):
        load_sessions(tmp_path)


def test_wrong_version_rejected(tmp_path):
    _write(tmp_path / "hw-session-c.json", "c", [S], version=2)
    with pytest.raises(SessionError, match="version"):
        load_sessions(tmp_path)
