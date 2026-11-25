"""Notebook distributions per script (spec 4.2). Lengths are in ruled-line pitch units.

Every list keeps all values, so later steps can sample the full distribution.
"""
from pathlib import Path

import cv2
import numpy as np

from hw.notebook.ink import ink_mask
from hw.notebook.labels import STRIKES, load_label
from hw.notebook.measure import baseline_row, slant, thickness, x_height
from hw.notebook.page import RuledLines, _paper_level

WRAP_GAP = 0.4  # a word needs at least this gap (in pitch) before it, as in hw.notebook.ink.WORD_GAP
KEYS = ("x_height", "thickness", "slant", "gap", "baseline_offset", "drift_slope", "drift_resid",
        "left_margin", "right_end", "strike")


def page_stats(page: np.ndarray, label: dict) -> dict[str, list[float]]:
    p = label["pitch"]
    # The page on disk is already deskewed, so the angle is 0.
    ruled = RuledLines(label["ruled_ys"], p, 0.0, label["x0"], label["x1"])
    ink = ink_mask(page, ruled)
    ys = np.asarray(ruled.ys)
    out: dict[str, list[float]] = {k: [] for k in KEYS}
    colors = []  # BGR rows of ink pixels in clean words, as on white paper
    on_white = np.stack([np.clip(page[:, :, c] / _paper_level(page[:, :, c]), 0, 1) * 255 for c in range(3)], 2)
    lines: dict[int, list] = {}
    for w in label["words"]:
        out["strike"].append(float(STRIKES.index(w["strike"])))
        crop = ink[w["y"]:w["y"] + w["h"], w["x"]:w["x"] + w["w"]]
        if not crop.any():
            continue
        base = w["y"] + baseline_row(crop)
        line = int(np.argmin(np.abs(ys - base)))  # the ruled line nearest the baseline (spec 6.4)
        offset = (base - ys[line]) / p  # positive is below the line
        lines.setdefault(line, []).append((w["x"], w["x"] + w["w"], offset, w["strike"]))
        if w["strike"] is None:
            out["x_height"].append(x_height(crop, p))
            out["thickness"].append(thickness(crop, p))
            out["slant"].append(slant(crop))
            out["baseline_offset"].append(offset)
            colors.append(on_white[w["y"]:w["y"] + w["h"], w["x"]:w["x"] + w["w"]][crop])
    for line, words in lines.items():
        words.sort(key=lambda w: (w[0], w[1]))
        # A struck-out word still takes space on the line, so it counts for gaps and margins.
        out["gap"] += [(b[0] - a[1]) / p for a, b in zip(words, words[1:])]
        if ruled.x0 >= p:  # else no margin line was found (hw.notebook.page._margin), and x0 is the page edge
            out["left_margin"].append((words[0][0] - ruled.x0) / p)
        # The end space is a line-break sample only when the next line's first word would not have
        # fit there. A point or paragraph that ends early, or the last line, says nothing about wraps.
        nxt = lines.get(line + 1)
        if nxt:
            end_space = ruled.x1 - words[-1][1]
            first = min(nxt, key=lambda w: w[0])
            if end_space < (first[1] - first[0]) + WRAP_GAP * p:
                out["right_end"].append(end_space / p)
        clean = [w for w in words if w[3] is None]
        if len(clean) >= 3:
            x = np.array([(a + b) / 2 / p for a, b, _, _ in clean])
            y = np.array([o for _, _, o, _ in clean])
            slope, icept = np.polyfit(x, y, 1)
            out["drift_slope"].append(float(slope))
            out["drift_resid"].append(float(np.std(y - (slope * x + icept))))
    result = {k: [float(v) for v in vs] for k, vs in out.items()}
    result["ink"] = np.concatenate(colors).tolist() if colors else []
    return result


def script_stats(labels_dir: Path, pages_dir: Path) -> dict[str, dict]:
    """Join the checked pages per script. Reads one page at a time to keep memory low."""
    result: dict[str, dict] = {}
    for f in sorted(Path(labels_dir).glob("*.json")):
        label = load_label(f)
        if not label["checked"]:
            continue
        page = cv2.imread(str(Path(pages_dir) / label["page"]))
        if page is None:
            raise FileNotFoundError(f"{f.name}: page image {label['page']} is missing")
        s = result.setdefault(label["script"], {k: [] for k in KEYS} | {"pages": 0, "ink": []})
        for k, vs in page_stats(page, label).items():
            s[k] += vs
        s["pages"] += 1
    for s in result.values():
        codes = s["strike"]
        s["words"] = len(codes)
        s["strike_rate"] = sum(c > 0 for c in codes) / len(codes) if codes else 0.0
        s["strike_shapes"] = {name: codes.count(float(i)) for i, name in enumerate(STRIKES) if name}
        ink = np.array(s.pop("ink"), float).reshape(-1, 3)
        if len(ink):
            s["ink_bgr"] = np.median(ink, axis=0).tolist()
            s["ink_sd"] = float(np.std(ink @ [0.114, 0.587, 0.299]))  # grey level, as cv2 computes it
    return result
