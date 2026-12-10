"""The owner's notes on words model H wrote badly (weak-<script>.json, "feedback"), archived when fixed.

Only the owner decides that a word is fixed: OCR read 9 of 11 noted words that the owner called wrong (2026-12-10).
Each new sheet shows the noted words; a note is archived after the owner does not flag its word and agrees.
"""
import json
from datetime import date
from pathlib import Path
from typing import Callable


def archive_fixed(path: Path, fixed: Callable[[str], bool], today: str | None = None) -> list[str]:
    """Move each note whose word `fixed` accepts to "archived", with the date. Returns those words."""
    data = json.loads(path.read_text(encoding="utf-8"))
    keep, done = [], []
    for note in data.get("feedback", []):
        (done if fixed(note["word"]) else keep).append(note)
    if done:
        day = today or date.today().isoformat()
        data["feedback"] = keep
        data["archived"] = data.get("archived", []) + [n | {"archived": day} for n in done]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return [n["word"] for n in done]
