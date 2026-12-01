"""Build the list of prompts that the owner writes on the iPad (spec 4.1)."""
import hashlib
import heapq
import json
import random
import string
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import regex

from hw.ngrams import count, ngrams, words_of
from hw.units import Script, units

Kind = Literal["unit", "pair", "triplet", "word", "line", "sentence", "number"]
NATIVE_DIGITS = {"devanagari": "०१२३४५६७८९", "kannada": "೦೧೨೩೪೫೬೭೮೯"}
MIN_UNIT_COUNT = 5
MIN_WORD_COUNT = 3


@dataclass
class Prompt:
    id: str
    text: str
    script: Script
    kind: Kind


def _grams(text: str, script: Script) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for w in words_of(text, script):
        us = units(w)
        out.update(ngrams(us, 2) + ngrams(us, 3))
    return out


def _greedy(candidates: list[str], script: Script, target: set, covered: set, n: int) -> list[str]:
    """Lazy greedy: pick the text that adds the most new target n-grams per unit of length."""
    info = {c: (_grams(c, script) & target, max(1, sum(len(units(w)) for w in words_of(c, script)))) for c in candidates}
    gain = lambda c: len(info[c][0] - covered) / info[c][1]
    heap = [(-gain(c), c) for c in candidates]
    heapq.heapify(heap)
    picked: list[str] = []
    while heap and len(picked) < n:
        _, c = heapq.heappop(heap)
        g = gain(c)
        if heap and g < -heap[0][0]:
            heapq.heappush(heap, (-g, c))  # the gain went down, so put it back
            continue
        picked.append(c)
        covered |= info[c][0]
    return picked


def _sentences(text: str, script: Script) -> list[str]:
    out = []
    for s in regex.split(r"[.!?।\n]+", text):
        s = " ".join(s.split())
        tokens = regex.findall(r"[\p{L}\p{M}\p{N}\u200c\u200d]+", s)
        # Keep plain sentences only: no quotes, brackets or colons, and a letter first.
        plain = regex.fullmatch(r"\p{L}[\p{L}\p{M}\p{N}\u200c\u200d ,\-]*", s)
        if plain and 4 <= len(tokens) <= 12 and len(words_of(s, script)) == len(tokens):
            out.append(s)
    return sorted(set(out))


def build_prompts(text: str, script: Script, top_pairs: int = 300, top_triplets: int = 200,
                  n_words: int | None = None, n_sentences: int | None = None, seed: int = 0) -> list[Prompt]:
    rng = random.Random(seed)
    c = count(text, script)
    out: list[tuple[Kind, str]] = []

    unit_texts = [u[0] for u, k in c[1].most_common() if k >= MIN_UNIT_COUNT and not u[0].isdigit()]
    if script == "roman":
        unit_texts += [ch for ch in string.ascii_letters if ch not in unit_texts]
    out += [("unit", u) for u in unit_texts]

    out += [("number", d) for d in string.digits + NATIVE_DIGITS.get(script, "")]
    out += [("number", str(rng.randint(10, 999999))) for _ in range(20)]
    if script in NATIVE_DIGITS:
        table = str.maketrans(string.digits, NATIVE_DIGITS[script])
        out += [("number", str(rng.randint(10, 999999)).translate(table)) for _ in range(5)]

    pairs = [g for g, _ in c[2].most_common(top_pairs)]
    triplets = [g for g, _ in c[3].most_common(top_triplets)]
    # No triplet prompts (owner's decision, 2026-11-23): alone they feel forced, and real words carry them.
    out += [("pair", "".join(g)) for g in pairs]

    target, covered = set(pairs) | set(triplets), set()
    # Rare words (names, typos) pack many pairs into few letters, but they feel forced to write.
    seen_words = Counter(words_of(text, script))
    common = sorted(w for w, k in seen_words.items() if k >= MIN_WORD_COUNT)
    out += [("word", w) for w in _greedy(common, script, target, covered, len(common) if n_words is None else n_words)]
    # None means the whole pool: order_for_coverage picks from it, so a fixed cap only makes the list run out.
    sentences = _sentences(text, script)
    out += [("sentence", s) for s in _greedy(sentences, script, target, covered, len(sentences) if n_sentences is None else n_sentences)]

    # Ids come from the text, so a new corpus does not give an old id to a different text.
    seen: dict[tuple[str, str], int] = {}
    prompts = []
    for kind, t in out:
        n = seen[(kind, t)] = seen.get((kind, t), -1) + 1
        h = hashlib.sha1(t.encode("utf-8")).hexdigest()[:8]
        prompts.append(Prompt(f"{script}-{kind}-{h}" + (f"-{n}" if n else ""), t, script, kind))
    return prompts


def capital_prompts(text: str, letters: str, have: Counter, need: int, done: set[str]) -> list[Prompt]:
    """Words that start with each chosen capital, until the owner has `need` samples of it.

    Roman coverage is counted in lowercase, so a capital (for example the bar of T) gets no prompts of its own.
    """
    words = Counter(w.capitalize() for w in words_of(text, "roman") if len(w) > 1)
    out = []
    for letter in letters:
        missing = need - have[letter]
        for w, _ in words.most_common():
            if missing <= 0:
                break
            p = Prompt(f"roman-word-{hashlib.sha1(w.encode('utf-8')).hexdigest()[:8]}", w, "roman", "word")
            if w[0] == letter and p.id not in done:
                out.append(p)
                missing -= 1
    return out


def capital_letter_prompts(have: Counter, need: int, done: set[str], per_prompt: int = 5,
                           letters: str = string.ascii_uppercase, script: Script = "roman") -> list[Prompt]:
    """Each letter alone, repeated up to `per_prompt` times ("Q Q Q Q Q"), until it has `need` samples.

    The default letters are the Roman capitals; the Hindi danda (।) uses it too.

    Ids are numbered per text, and written ids are skipped, so a new list never repeats a written prompt.
    """
    out = []
    for letter in letters:
        missing, n = need - have[letter], 0
        while missing > 0:
            text = " ".join([letter] * min(per_prompt, missing))
            pid = f"{script}-unit-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}-{n}"
            n += 1
            if pid in done:
                continue
            out.append(Prompt(pid, text, script, "unit"))
            missing -= text.count(letter)
    return out


def word_lines(prompts: list[Prompt], script: Script, per_line: int = 5) -> list[Prompt]:
    """Put the word prompts of one script on shared screens of `per_line` words, in order: fewer Next taps.

    Owner, 2026-12-01: the same ink in fewer screens. A line takes the place of its first word.
    """
    out: list = []
    line = None
    for p in prompts:
        if p.kind != "word" or p.script != script:
            out.append(p)
            continue
        if line is None or len(line) == per_line:
            line = []
            out.append(line)
        line.append(p)

    def merge(ws: list[Prompt]) -> Prompt:
        text = " ".join(w.text for w in ws)
        return Prompt(f"{script}-line-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}", text, script, "line")
    return [x if isinstance(x, Prompt) else merge(x) for x in out]


def write_prompts(prompts: list[Prompt], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(p) for p in prompts], ensure_ascii=False, indent=1), encoding="utf-8")


def _prompt_grams(p: Prompt) -> Counter:
    c = count(p.text, p.script)
    return Counter({(p.script, n, g): k for n in (1, 2, 3) for g, k in c[n].items()})


def order_for_coverage(prompts: list[Prompt], targets: set, have: Counter, need: int = 3) -> list[Prompt]:
    """Lazy greedy: next comes the prompt that adds the most missing target instances per unit written.

    targets and have use (script, n, gram) keys. A target is missing until it has `need` instances.
    Prompts that add nothing are left out, so the list holds only the work that is left.
    """
    have = Counter(have)
    info = []
    for p in prompts:
        g = _prompt_grams(p)
        info.append(({k: v for k, v in g.items() if k in targets}, max(1, sum(v for k, v in g.items() if k[1] == 1))))

    def gain(i: int) -> float:
        useful, length = info[i]
        return sum(min(v, max(0, need - have[k])) for k, v in useful.items()) / length

    heap = [(-gain(i), i) for i in range(len(prompts))]
    heapq.heapify(heap)
    picked = []
    while heap:
        _, i = heapq.heappop(heap)
        g = gain(i)
        if g <= 0:
            continue
        if heap and g < -heap[0][0]:
            heapq.heappush(heap, (-g, i))  # the gain went down, so put it back
            continue
        picked.append(i)
        have.update(info[i][0])
    return [prompts[i] for i in picked]
