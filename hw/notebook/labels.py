"""Label files: the word boxes, strike-out tags and word texts of one notebook page (spec 4.2)."""
import json
import re
from dataclasses import asdict
from pathlib import Path

import cv2

from hw.notebook.ink import ink_mask, propose_words
from hw.notebook.ocr import OcrError, read_words
from hw.notebook.ocr_boxes import words_from_tokens
from hw.notebook.page import PageError, find_ruled_lines, flatten, has_color, load_pages
from hw.units import SCRIPTS

STRIKES = (None, "single", "double", "scribble")


class LabelError(ValueError):
    pass


def check_label(data, name: str) -> dict:
    def bad(msg: str) -> LabelError:
        return LabelError(f"{name}: {msg}")
    if not isinstance(data, dict) or data.get("version") != 1:
        raise bad("not a version 1 label file")
    if data.get("script") not in SCRIPTS:
        raise bad(f"unknown script {data.get('script')!r}")
    if not isinstance(data.get("checked"), bool) or not isinstance(data.get("page"), str):
        raise bad("checked or page is missing")
    num = (int, float)
    if not isinstance(data.get("pitch"), num) or data["pitch"] <= 0:
        raise bad("pitch is not a positive number")
    if not isinstance(data.get("ruled_ys"), list) or not all(isinstance(y, num) for y in data["ruled_ys"]):
        raise bad("ruled_ys is not a list of numbers")
    if not all(isinstance(data.get(k), int) for k in ("x0", "x1")):
        raise bad("x0 or x1 is not a whole number")
    if not isinstance(data.get("words"), list):
        raise bad("words is not a list")
    for i, w in enumerate(data["words"]):
        if not isinstance(w, dict) or not all(isinstance(w.get(k), int) for k in ("x", "y", "w", "h")):
            raise bad(f"word {i}: x, y, w or h is not a whole number")
        if w["w"] <= 0 or w["h"] <= 0:
            raise bad(f"word {i}: w and h must be more than 0")
        if w.get("strike") not in STRIKES:
            raise bad(f"word {i}: unknown strike {w.get('strike')!r} (use single, double or scribble)")
        if not isinstance(w.get("text", ""), str):
            raise bad(f"word {i}: text is not text")
    return data


def load_label(path: Path) -> dict:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise LabelError(f"{path.name}: cannot read: {e}") from e
    return check_label(data, path.name)


def import_pages(inbox: Path, out: Path, script: str) -> list[str]:
    """Deskew each new page, propose word boxes, and write the page and its label file.

    A page that already has a label file is skipped, so the owner's corrections stay.
    """
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    done = []
    for f in sorted(p for p in Path(inbox).iterdir() if not p.name.startswith(".")):
        try:
            for name, img in load_pages(f):
                saved = _import_one(name, img, out, script)
                if saved:
                    done.append(saved)
        except PageError as e:  # a file that cannot be read; the other files continue
            print(f"Skipped: {e}")
    return done


def _import_one(name: str, img, out: Path, script: str) -> str | None:
    """Returns the safe page name, or None when the page is skipped."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name)  # the labeler allows only these in a page name
    label_path = out / "labels" / f"{name}.json"
    if label_path.exists():
        return None
    if not has_color(img):
        print(f"Skipped: {name}: the scan has no color, so blue ink cannot be found. Scan it again in Color.")
        return None
    try:
        img = flatten(img, name)  # photos curl and tilt; this makes every ruled line straight
        r = find_ruled_lines(img, name)
    except PageError as e:  # one bad page; the other pages continue
        print(f"Skipped: {e}")
        return None
    png = out / "pages" / f"{name}.png"
    cv2.imwrite(str(png), img)
    ink = ink_mask(img, r)
    words = None
    if script == "devanagari":  # the gap rule cannot split Hindi words, so the OCR words set the boxes
        try:
            words = words_from_tokens(ink, read_words(png, "hi-IN"), r.pitch, r.ys)
        except OcrError as e:
            print(f"{name}: no OCR ({e}). The word boxes come from the gaps; check them.")
    if words is None:
        words = [{**asdict(b), "strike": None} for b in propose_words(ink, r)]
    label = {"version": 1, "page": f"{name}.png", "script": script, "checked": False,
             "pitch": r.pitch, "ruled_ys": r.ys, "x0": r.x0, "x1": r.x1, "words": words}
    label_path.write_text(json.dumps(label, indent=1), encoding="utf-8")
    return name
