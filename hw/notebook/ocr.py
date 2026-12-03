"""Apple Vision OCR of a page image, through the small Swift tool vision_ocr.swift (macOS only, free).

The tool is compiled once with swiftc into ~/.cache/hw/, under a name from the source hash, so a changed
source compiles again.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).with_name("vision_ocr.swift")
CACHE = Path.home() / ".cache" / "hw"


class OcrError(RuntimeError):
    pass


def _tool() -> Path:
    if sys.platform != "darwin":
        raise OcrError("Apple Vision OCR needs macOS")
    exe = CACHE / f"vision_ocr-{hashlib.sha1(SOURCE.read_bytes()).hexdigest()[:12]}"
    if not exe.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(["swiftc", "-O", str(SOURCE), "-o", str(exe)], capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise OcrError(f"cannot compile the OCR tool: {e}") from e
        if r.returncode:
            raise OcrError(f"cannot compile the OCR tool: {r.stderr.strip()[-300:]}")
    return exe


def read_words(png: Path, lang: str) -> list[dict]:
    """OCR words of one image as [{"text", "box": [x, y, w, h] in pixels, y down}]."""
    try:
        r = subprocess.run([str(_tool()), lang, str(png)], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise OcrError(f"OCR failed: {e}") from e
    if r.returncode or r.stderr.strip():
        raise OcrError(f"OCR failed: {r.stderr.strip() or r.returncode}")
    return [{"text": t["text"], "box": t["box"]} for t in map(json.loads, r.stdout.splitlines())]
