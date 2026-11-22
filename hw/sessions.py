"""Load iPad session files (spec 4.1) and check them before use."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from hw.units import SCRIPTS, Script


class SessionError(ValueError):
    pass


@dataclass
class Sample:
    session_id: str
    prompt_id: str
    text: str
    script: Script
    kind: str
    strokes: list[list[dict]]
    canvas: dict
    line_pitch: float
    lines_y: list[float]


def _check_sample(name: str, i: int, s: dict) -> Sample:
    def bad(msg: str) -> SessionError:
        return SessionError(f"{name}: sample {i}: {msg}")
    if not isinstance(s, dict):
        raise bad("not an object")
    for key in ("prompt_id", "text", "kind"):
        if not isinstance(s.get(key), str):
            raise bad(f"{key} is not text")
    if s.get("script") not in SCRIPTS:
        raise bad(f"unknown script {s.get('script')!r}")
    strokes = s.get("strokes") or []
    if not isinstance(strokes, list) or not strokes or any(not isinstance(st, list) or not st for st in strokes):
        raise bad("empty strokes")
    num = (int, float)
    for st in strokes:
        if not all(isinstance(p, dict) and all(isinstance(p.get(k), num) for k in "xyt") for p in st):
            raise bad("a point has no numeric x, y or t")
        if any(b["t"] < a["t"] for a, b in zip(st, st[1:])):
            raise bad("time goes down inside a stroke")
    return Sample("", s["prompt_id"], s["text"], s["script"], s["kind"], strokes,
                  s.get("canvas", {}), s.get("line_pitch", 0), s.get("lines_y", []))


def _check_session(name: str, data) -> list[Sample]:
    if not isinstance(data, dict) or not isinstance(data.get("session_id"), str):
        raise SessionError(f"{name}: not a session file (no session_id)")
    if data.get("version") != 1:
        raise SessionError(f"{name}: unknown version {data.get('version')!r}")
    out = []
    for i, s in enumerate(data.get("samples", [])):
        sample = _check_sample(name, i, s)
        sample.session_id = data["session_id"]
        out.append(sample)
    return out


def load_sessions(folder: Path) -> list[Sample]:
    out: dict[tuple[str, str], Sample] = {}
    for path in sorted(Path(folder).glob("hw-session-*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise SessionError(f"{path.name}: cannot read: {e}") from e
        for sample in _check_session(path.name, data):
            # The same file can arrive twice (AirDrop and Gmail), so keep each sample once.
            out[(sample.session_id, sample.prompt_id)] = sample
    return list(out.values())


def save_upload(body: bytes, folder: Path) -> Path:
    """Check a session sent by the iPad page, then save it as a session file."""
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SessionError(f"upload: not JSON: {e}") from e
    _check_session("upload", data)
    # The id becomes part of a file name, so allow only the hex ids that the page makes.
    if not re.fullmatch(r"[0-9a-f]{1,32}", data["session_id"]):
        raise SessionError("upload: bad session_id")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"hw-session-{data['session_id']}.json"
    path.write_bytes(body)
    return path
