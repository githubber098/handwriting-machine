"""Put model A's words on notebook pages (spec 6.4, 6.5, 6.6).

Lengths are in ruled-line pitch units. x = 0 is the margin line; line k of a page has its ruled line at y = k.
"""
from dataclasses import dataclass

import numpy as np

from hw.model.render import Style, Word

# Measured on the 6 checked notebook pages (2026-11-26).
LINES = 34          # ruled lines per page
FIRST_LINE = 1      # the top ruled line stays empty, as on the owner's full pages
LINE_WIDTH = 25.0   # from the margin line to the right page edge
MARGIN = 3.0        # paper left of the margin line
TOP = 2.0           # paper above the first ruled line
ABOVE_Y = -0.6      # baseline of a correction written above struck words (measured 0.49 to 0.71 above the line)
ABOVE_SPILL = 0.5   # a correction may end this far right of the struck words; later words go on the line
TIGHT_GAP = 0.1     # gap after a false start
CUT_GAP = 0.15      # gap from the end of a cut line to the next word, when nothing is written above (owner)
# Neat mode (spec 6.5): settings chosen by the builder.
NEAT_GAP = 0.5      # gaps move halfway to their mean
NEAT_SIZE = 1.05    # letters 5% bigger
NEAT_OFFSET = 0.05  # baselines stay within this distance of the ruled line
MAX_PAGES = 5
WORDS_PER_PAGE = 400


@dataclass
class Edit:
    struck: list[Word]  # draft words
    above: list[Word]   # the real words written above the struck words
    tight: bool = False  # a false start: the next word follows at TIGHT_GAP
    shape: str | None = None  # single, double or z: one cut across all struck words (hw.model.strike.strike)


def tokens(text: str) -> list[str | None]:
    """The words of the text; None starts a new line. A blank line gives two None, so one ruled line stays empty."""
    out: list[str | None] = []
    for i, line in enumerate(text.split("\n")):
        if i:
            out.append(None)
        out += line.split()
    while out and out[-1] is None:  # end-of-text newlines would open an empty line or page
        out.pop()
    return out


def _ends(w: Word) -> tuple[float, float]:
    x = np.concatenate(w.strokes)[:, 0]
    return float(x.min()), float(x.max())


def _move(w: Word, dx: float, dy: float) -> Word:
    return Word([s + [dx, dy] for s in w.strokes], w.widths, w.hit_limit)


def layout(words: list[Word | Edit | None], style: Style, rng: np.random.Generator, neat: bool = False
           ) -> list[list[Word]]:
    """Pages of words in page coordinates. Words wrap at the right edge as in the notebook."""
    right_min = float(np.min(style.right_end))
    mean_gap = float(np.mean(style.gap))
    pages: list[list[Word]] = [[]]
    state = {"k": FIRST_LINE - 1}

    def new_line():
        state["k"] += 1
        if state["k"] == LINES:
            pages.append([])
            state["k"] = FIRST_LINE
        state.update(x=None, start=float(rng.choice(style.left_margin)), slope=float(rng.choice(style.drift_slope)),
                     prev=None, tight=None)

    def gap(w: Word) -> float:
        g = float(rng.choice(style.gap))
        if neat:
            g = mean_gap + NEAT_GAP * (g - mean_gap)
        if state["tight"] is not None:
            g = state["tight"]
        return g + (np.mean(state["prev"].widths) + np.mean(w.widths)) / 2

    def offset(x_mid: float) -> float:
        o = float(rng.choice(style.baseline_offset)) + state["slope"] * (x_mid - LINE_WIDTH / 2)
        return float(np.clip(o, -NEAT_OFFSET, NEAT_OFFSET)) if neat else o

    def place(run: list[Word]) -> list[Word]:
        """Put a run of words on the current line, or on the next one if it does not fit. Returns them placed."""
        for attempt in range(2):
            xs, x = [], state["x"]
            draws = rng.bit_generator.state
            for w in run:
                lo, hi = _ends(w)
                x = state["start"] if x is None else x + gap(w)
                xs.append(x - lo)
                x += hi - lo
                state["prev"], state["tight"] = w, None
            if attempt or state["x"] is None or x <= LINE_WIDTH - right_min:
                break
            rng.bit_generator.state = draws  # the same samples on the new line
            new_line()
        state["x"] = x
        k = state["k"]
        placed = []
        for w, dx in zip(run, xs):
            lo, hi = _ends(w)
            placed.append(_move(w, dx, k + offset(dx + (lo + hi) / 2)))
        pages[-1].extend(placed)
        return placed

    new_line()
    for item in words:
        if item is None:
            new_line()
        elif isinstance(item, Word):
            place([item])
        else:
            before = (state["k"], len(pages), state["x"])
            struck = place(item.struck)
            k = state["k"]
            # the cut may not reach back into the word before it on the same line
            floor = before[2] + 0.05 if before[2] is not None and before[:2] == (k, len(pages)) else -np.inf
            if item.shape:  # one cut across the whole run, drawn relative to the line's ruled line
                from hw.model.strike import strike
                run = Word([s - [0, k] for w in struck for s in w.strokes], [v for w in struck for v in w.widths])
                shape = item.shape if len(struck) == 1 else "single"  # two cuts across a run looked wrong (owner)
                cut = strike(run, shape, rng)
                n = len(run.strokes)
                lines = [np.column_stack([np.maximum(s[:, 0], floor), s[:, 1] + k]) for s in cut.strokes[n:]]
                pages[-1].append(Word(lines, cut.widths[n:]))
                cut_hi = max(c[:, 0].max() for c in cut.strokes[n:])
            run_lo, run_hi = min(_ends(w)[0] for w in struck), max(_ends(w)[1] for w in struck)
            k, spill = state["k"], []
            lo, hi = _ends(item.above[0]) if item.above else (0.0, 0.0)
            x = max(min(run_lo, LINE_WIDTH - right_min - (hi - lo)), 0.0)  # the real word stays on the page
            for i, w in enumerate(item.above):
                lo, hi = _ends(w)
                if i:
                    x += float(rng.choice(style.gap)) + (np.mean(item.above[i - 1].widths) + np.mean(w.widths)) / 2
                if i and x + hi - lo > run_hi + ABOVE_SPILL:
                    spill = item.above[i:]
                    break
                y = k + ABOVE_Y + state["slope"] * (x + (hi - lo) / 2 - LINE_WIDTH / 2)
                pages[-1].append(_move(w, x - lo, y))
                x += hi - lo
            for w in spill:
                place([w])
            if not item.above and item.shape and state["x"] is not None:
                # The next word comes a tiny bit after the cut line: no whole word gap, not joined (owner).
                state["x"] = max(state["x"], cut_hi)
                state["tight"] = TIGHT_GAP if item.tight else CUT_GAP
            else:
                state["tight"] = TIGHT_GAP if item.tight else None
    return pages
