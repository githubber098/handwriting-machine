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


@pytest.mark.parametrize("bad", [
    {**S, "text": None},
    {**S, "strokes": [[["x", 0]]]},
    {**S, "strokes": [[{"x": 0, "y": 0, "t": "0", "p": 0.5}]]},
    {**S, "strokes": [[{"t": 0, "p": 0.5}]]},
    ["not", "a", "dict"],
])
def test_bad_types_name_file_and_sample(tmp_path, bad):
    _write(tmp_path / "hw-session-d.json", "d", [bad])
    with pytest.raises(SessionError, match=r"hw-session-d\.json: sample 0"):
        load_sessions(tmp_path)


def test_missing_session_id_and_list_file(tmp_path):
    (tmp_path / "hw-session-e.json").write_text(json.dumps({"version": 1, "samples": [S]}), encoding="utf-8")
    with pytest.raises(SessionError, match="hw-session-e.json"):
        load_sessions(tmp_path)
    (tmp_path / "hw-session-e.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SessionError, match="hw-session-e.json"):
        load_sessions(tmp_path)


def _body(sid="c64c448b77fa", samples=(S,)):
    return json.dumps({"version": 1, "session_id": sid, "created": "x", "device": "ipad", "samples": list(samples)}).encode()


def test_save_upload_writes_session_file(tmp_path):
    from hw.sessions import save_upload
    path = save_upload(_body(), tmp_path)
    assert path == tmp_path / "hw-session-c64c448b77fa.json"
    assert len(load_sessions(tmp_path)) == 1


def test_save_upload_rejects_path_in_session_id(tmp_path):
    from hw.sessions import save_upload
    with pytest.raises(SessionError, match="session_id"):
        save_upload(_body(sid="../../evil"), tmp_path)
    assert not list(tmp_path.parent.glob("evil*"))


def test_save_upload_rejects_bad_sample(tmp_path):
    from hw.sessions import save_upload
    with pytest.raises(SessionError, match="sample 0"):
        save_upload(_body(samples=[{**S, "strokes": []}]), tmp_path)
    assert not list(tmp_path.iterdir())


def test_save_upload_rejects_bad_json(tmp_path):
    from hw.sessions import save_upload
    with pytest.raises(SessionError):
        save_upload(b"not json", tmp_path)
