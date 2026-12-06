"""Command line: python -m hw corpus | prompts | coverage | serve."""
import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from collections import Counter
from itertools import chain, zip_longest
from pathlib import Path

from hw.corpus import fetch_corpus
from hw.coverage import DEFAULT_TOP, coverage, wanted, written
from hw.ngrams import count
from hw.prompts import build_prompts, capital_letter_prompts, capital_prompts, order_for_coverage, write_prompts

CAPITAL_NEED = 40  # samples wanted of each capital chosen with --capitals
from hw.sessions import SessionError, load_sessions, save_upload
from hw.units import SCRIPTS

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "data/notebook"
MODEL = ROOT / "data/model"


def mix(per_script):
    """Take one prompt from each (script, kind) group in turn, so every session has all kinds."""
    groups: dict = {}
    for ps in per_script:
        for p in ps:
            groups.setdefault((p.script, p.kind), []).append(p)
    return [x for x in chain.from_iterable(zip_longest(*groups.values())) if x is not None]


def cmd_corpus(a):
    a.corpus.mkdir(parents=True, exist_ok=True)
    for s in SCRIPTS:
        text = fetch_corpus(s, a.articles)
        (a.corpus / f"{s}.txt").write_text(text, encoding="utf-8")
        print(f"{s}: {len(text):,} characters")


def cmd_corpus_stories(a):
    from hw.corpus import fetch_wikisource, story_titles
    a.corpus.mkdir(parents=True, exist_ok=True)
    text = fetch_wikisource(story_titles())
    (a.corpus / "devanagari-stories.txt").write_text(text, encoding="utf-8")
    print(f"devanagari-stories: {len(text):,} characters")


def rebuild_prompts(corpus: Path, sessions: Path, out_path: Path, scripts, need: int = 3, capitals: str = "",
                    capital_letters: int = 0, weak_dir: Path = MODEL) -> int:
    """Write the prompt list, best new coverage per unit first, counted against the samples already written.

    First come single Roman capitals, until each has `capital_letters` samples; then words for the chosen
    capitals, until each has CAPITAL_NEED samples.
    """
    texts = {s: (corpus / f"{s}.txt").read_text(encoding="utf-8") for s in scripts}
    for s in scripts:  # everyday text (Hindi spec 5.1), when it was fetched
        if (corpus / f"{s}-stories.txt").exists():
            texts[s] += "\n" + (corpus / f"{s}-stories.txt").read_text(encoding="utf-8")
    candidates = mix([build_prompts(texts[s], s) for s in scripts])
    samples = load_sessions(sessions) if sessions.exists() else []
    done = {x.prompt_id for x in samples}
    candidates = [p for p in candidates if p.id not in done]
    if "devanagari" in scripts:
        # Model H does not join pieces (Hindi spec 6), so single aksharas and pairs only cost screens.
        candidates = [p for p in candidates if p.script != "devanagari" or p.kind not in ("unit", "pair")]
    targets, have = set(), Counter()
    for s in scripts:
        counts = count(texts[s], s)
        t = {(s, n, g) for n, k in DEFAULT_TOP.items() for g in wanted(counts, n, k, s)}
        have.update({(s, n, g): v for n, c in written(samples, s).items() for g, v in c.items()})
        weak_file = weak_dir / f"weak-{s}.json"
        if weak_file.exists():  # after `hw model probe`: only what model H spells wrong, `need` more samples each
            weak = set(json.loads(weak_file.read_text(encoding="utf-8"))["units"])
            t = {k for k in t if weak & set(k[2])}
            have.update({k: -have[k] for k in t})
        targets |= t
    out = order_for_coverage(candidates, targets, have, need)
    caps = Counter(c for x in samples if x.script == "roman" for c in x.text if c.isupper())
    if capitals:
        out = capital_prompts(texts["roman"], capitals, caps, CAPITAL_NEED, done) + out
    if capital_letters:
        out = capital_letter_prompts(caps, capital_letters, done) + out
    if "devanagari" in scripts:  # sentence prompts drop the danda, so it gets prompts of its own
        dandas = Counter(c for x in samples if x.script == "devanagari" for c in x.text if c == "।")
        out = capital_letter_prompts(dandas, need, done, letters="।", script="devanagari") + out
    write_prompts(out, out_path)
    return len(out)


def cmd_prompts(a):
    try:
        n = rebuild_prompts(a.corpus, a.sessions, a.out, a.scripts, a.need, a.capitals, a.capital_letters)
    except SessionError as e:
        sys.exit(f"Error: {e}")
    print(f"{n} prompts written to {a.out}, best new coverage first")


def cmd_coverage(a):
    try:
        samples = load_sessions(a.sessions) if a.sessions.exists() else []
    except SessionError as e:
        sys.exit(f"Error: {e}")
    counts = {s: count((a.corpus / f"{s}.txt").read_text(encoding="utf-8"), s) for s in SCRIPTS}
    report = coverage(samples, counts)
    print(f"{len(samples)} samples loaded from {a.sessions}")
    for s, rows in report.items():
        print(f"\n{s}")
        print(f"  {'':8} {'covered':>8} {'total':>6} {'%':>5}  first missing")
        for n, name in ((1, "unit"), (2, "pair"), (3, "triplet")):
            r = rows[n]
            pct = 100 * r["covered"] / r["total"] if r["total"] else 0
            miss = " ".join("".join(g) for g in r["missing"][:10])
            print(f"  {name:8} {r['covered']:>8} {r['total']:>6} {pct:>4.0f}%  {miss}")


class NoStoreHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # The browser must not keep an old prompts.json, label or app.js after a change.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Handler(NoStoreHandler):
    """Serves the page, and takes POST /upload from the Send to Mac button."""
    sessions = ROOT / "data/sessions"
    corpus = ROOT / "data/corpus"
    prompts_out = ROOT / "collector/prompts.json"
    need = 3  # samples wanted per letter, pair and triplet; set by serve --need
    capitals = ""  # set by serve --capitals
    capital_letters = 0  # set by serve --capital-letters

    def do_POST(self):
        if self.path != "/upload":
            return self.send_error(404)
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= 50_000_000:
            return self.send_error(413, "Session too big or empty")
        try:
            path = save_upload(self.rfile.read(n), self.sessions)
        except SessionError as e:
            return self.send_error(400, str(e))
        print(f"Saved {path.name}")
        if self.prompts_out.exists():
            # New samples change what is missing, so put the most useful prompts first again.
            try:
                scripts = {p["script"] for p in json.loads(self.prompts_out.read_text(encoding="utf-8"))}
                scripts = sorted(scripts | ({"roman"} if self.capitals or self.capital_letters else set()))
                rebuild_prompts(self.corpus, self.sessions, self.prompts_out, scripts, self.need, self.capitals,
                                self.capital_letters)
                print("Prompt list reordered")
            except (OSError, ValueError) as e:  # the session is saved, so only the order stays old
                print(f"Prompt list not reordered: {e}")
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


class LabelHandler(NoStoreHandler):
    """Serves the labeler page, the notebook page images, and the label files."""
    data = NOTEBOOK
    NAME = re.compile(r"[A-Za-z0-9._-]+")

    def _name(self, prefix: str, suffix: str = ""):
        name = urllib.parse.unquote(self.path[len(prefix):])
        name = name[: -len(suffix)] if suffix and name.endswith(suffix) else name
        # The name becomes part of a file path, so allow no slashes and no "..".
        return name if self.NAME.fullmatch(name) and ".." not in name else None

    def do_GET(self):
        if self.path == "/api/pages":
            from hw.notebook.labels import LabelError, load_label
            out = []
            for f in sorted((self.data / "labels").glob("*.json")):
                try:
                    out.append({"name": f.stem, "checked": load_label(f)["checked"]})
                except LabelError:
                    out.append({"name": f.stem, "checked": False})
            return self.send_json(out)
        for prefix, folder, suffix in (("/api/labels/", "labels", ".json"), ("/pages/", "pages", ".png")):
            if self.path.startswith(prefix):
                name = self._name(prefix, suffix if prefix == "/pages/" else "")
                path = self.data / folder / f"{name}{suffix}" if name else None
                if not path or not path.exists():
                    return self.send_error(404)
                body = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if suffix == ".json" else "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        return super().do_GET()

    def do_POST(self):
        from hw.notebook.labels import LabelError, check_label
        # Only the labeler page may write. A JSON content type makes the browser ask first for any
        # other site (CORS preflight, which this server refuses), and the Host check stops DNS rebinding.
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_address[1]}":
            return self.send_error(403)
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.send_error(415)
        name = self._name("/api/labels/") if self.path.startswith("/api/labels/") else None
        if not name:
            return self.send_error(404)
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= 10_000_000:
            return self.send_error(413)
        try:
            data = check_label(json.loads(self.rfile.read(n)), f"{name}.json")
        except (ValueError, LabelError) as e:
            return self.send_error(400, str(e))
        path = self.data / "labels" / f"{name}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)  # a crash during the write never leaves half a label file
        self.send_json({"saved": name})


def cmd_notebook_stats(a):
    import numpy as np
    from hw.notebook.labels import LabelError
    from hw.notebook.stats import script_stats
    try:
        stats = script_stats(a.data / "labels", a.data / "pages")
    except (LabelError, FileNotFoundError) as e:
        sys.exit(f"Error: {e}")
    if not stats:
        sys.exit("No checked pages yet. Tick Page checked in the labeler and press Save.")
    out = a.data / "stats.json"
    out.write_text(json.dumps(stats), encoding="utf-8")
    for script, st in stats.items():
        print(f"\n{script}: {st['pages']} pages, {st['words']} words, strike-out rate {st['strike_rate']:.1%}"
              f" (single {st['strike_shapes']['single']}, double {st['strike_shapes']['double']},"
              f" scribble {st['strike_shapes']['scribble']})")
        print(f"  {'':16} {'10%':>7} {'median':>7} {'90%':>7}   (lengths in line spacings, slant in degrees)")
        for k in ("x_height", "thickness", "slant", "gap", "baseline_offset", "drift_slope", "drift_resid",
                  "left_margin", "right_end"):
            v = st[k]
            row = " ".join(f"{x:>7.3f}" for x in np.percentile(v, [10, 50, 90])) if v else "      -       -       -"
            print(f"  {k:16} {row}")
    print(f"\nSaved to {out}")


def cmd_label(a):
    LabelHandler.data = a.data
    print(f"Open this address in a browser on this Mac: http://127.0.0.1:{a.port}")
    print("Press Ctrl+C to stop.")
    handler = functools.partial(LabelHandler, directory=str(ROOT / "labeler"))
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler).serve_forever()


def cmd_serve(a):
    # The .local name stays the same when the IP changes, so Safari keeps the same saved session.
    name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    print(f"Open this address in iPad Safari: http://{name or '<your Mac name>'}.local:{a.port}")
    print("Press Ctrl+C to stop.")
    Handler.need = a.need
    Handler.capitals = a.capitals
    Handler.capital_letters = a.capital_letters
    handler = functools.partial(Handler, directory=str(ROOT / "collector"))
    http.server.ThreadingHTTPServer(("0.0.0.0", a.port), handler).serve_forever()


def cmd_notebook_import(a):
    from hw.notebook.labels import import_pages  # OpenCV loads only for notebook commands
    if not a.inbox.exists():
        sys.exit(f"Error: {a.inbox} does not exist. Put your scans there first.")
    names = import_pages(a.inbox, a.out, a.script)
    print(f"{len(names)} new pages imported: {' '.join(names) or '-'}")


def _model_items(stage: str, sessions: Path):
    from hw.model.data import owner_items
    if stage == "finetune":
        return owner_items(sessions)
    from hw.model.brush import items
    if not (MODEL / "brush.npz").exists():
        sys.exit("Error: data/model/brush.npz is missing. Run: uv run python -m hw model prep-brush")
    return items(MODEL / "brush.npz")


def cmd_model_prep_brush(a):
    from hw.model.brush import prep
    if not a.src.exists():
        sys.exit(f"Error: {a.src} is missing. Download the BRUSH zip there first (see README).")
    print(prep(a.src, MODEL / "brush.npz", a.sessions))


MIN_HINDI = 50  # fewer samples cannot make a train and a validation set worth a run


def cmd_model_prep_cpar(a):
    from hw.model.cpar import owner_scale, prep
    from hw.model.data import owner_items
    if not a.src.exists():
        sys.exit(f"Error: {a.src} is missing. Unpack Devnagari_Character_*.rar from CPAR-2012 (figshare) there first.")
    items = owner_items(a.sessions, "devanagari") if a.sessions.exists() else []
    if len(items) < MIN_HINDI:
        sys.exit(f"Error: {len(items)} Hindi samples. The traced letters take their size from yours: write more first.")
    height, step = owner_scale(items)
    print(prep(a.src, MODEL / "cpar.npz", height, step))


def cmd_model_prep_fonts(a):
    from hw.model.cpar import owner_scale
    from hw.model.data import owner_items
    from hw.model.fontwords import prep
    fonts = sorted(a.fonts.glob("*.ttf"))
    if not fonts or not shutil.which("hb-view"):
        sys.exit(f"Error: put Devanagari .ttf fonts in {a.fonts} (for example Kalam from Google Fonts), "
                 "and install hb-view: brew install harfbuzz")
    items = owner_items(a.sessions, "devanagari") if a.sessions.exists() else []
    if len(items) < MIN_HINDI:
        sys.exit(f"Error: {len(items)} Hindi samples. The traced words take their size from yours: write more first.")
    text = "\n".join(f.read_text(encoding="utf-8") for f in sorted(a.corpus.glob("devanagari*.txt")))
    print(prep(text, fonts, MODEL / "fontwords.npz", *owner_scale(items), n=a.words, per=3))


def cmd_model_prep_iiit(a):
    from hw.model.cpar import owner_scale
    from hw.model.data import owner_items
    from hw.model.iiit import prep
    parquets = sorted(a.src.glob("train-*.parquet"))
    if not parquets:
        sys.exit(f"Error: no train-*.parquet in {a.src}. Download them from "
                 "huggingface.co/datasets/c3rl/IIIT-INDIC-HW-WORDS-Hindi (data/ folder) first.")
    items = owner_items(a.sessions, "devanagari") if a.sessions.exists() else []
    if len(items) < MIN_HINDI:
        sys.exit(f"Error: {len(items)} Hindi samples. The traced words take their size from yours: write more first.")
    print(prep(parquets, MODEL / "iiitwords.npz", *owner_scale(items)))


def cmd_model_prep_self(a):
    import time
    from hw.model.cpar import owner_scale
    from hw.model.data import owner_items
    from hw.model.selfwords import prep, words_for
    text = "\n".join(f.read_text(encoding="utf-8") for f in sorted(a.corpus.glob("devanagari*.txt")))
    height = owner_scale(owner_items(a.sessions, "devanagari"))[0]
    deadline = time.time() + a.hours * 3600 if a.hours else None
    prep(CKPT["devanagari"], words_for(text, a.words), MODEL / "selfwords.npz", height, a.keep, a.tries,
         workers=a.workers, deadline=deadline, pass_=a.pass_)


def cmd_model_train(a):
    from dataclasses import replace
    from hw.model import train
    cfg = train.PRETRAIN if a.stage == "pretrain" else train.FINETUNE
    if a.script == "devanagari" and a.stage == "pretrain":
        cfg = train.CPAR
    if a.stage == "fonts":
        cfg = train.FONTS
    if a.stage == "self":
        cfg = train.SELF
    if a.steps:
        cfg = replace(cfg, steps=a.steps)
    if a.script == "devanagari":
        if a.stage == "pretrain":  # model A, then traced CPAR-2012 letters (CC BY 4.0), then the owner's samples
            from hw.model.brush import items as npz_items
            if not (MODEL / "cpar.npz").exists():
                sys.exit("Error: data/model/cpar.npz is missing. Run: uv run python -m hw model prep-cpar")
            items, ckpt = npz_items(MODEL / "cpar.npz"), MODEL / "devanagari-cpar.ckpt"
        elif a.stage == "fonts":  # then traced font words: no unfinished words on the sheet (2026-12-05)
            from hw.model.brush import items as npz_items
            if not (MODEL / "fontwords.npz").exists():
                sys.exit("Error: data/model/fontwords.npz is missing. Run: uv run python -m hw model prep-fonts")
            items, ckpt = npz_items(MODEL / "fontwords.npz"), MODEL / "devanagari-fonts.ckpt"
            if (MODEL / "iiitwords.npz").exists():  # and traced IIIT handwriting scans (2026-12-06)
                items += npz_items(MODEL / "iiitwords.npz")
        elif a.stage == "self":  # then model H's own words that OCR reads exactly (prep-self, 2026-12-06)
            from hw.model.brush import items as npz_items
            if not (MODEL / "selfwords.npz").exists():
                sys.exit("Error: data/model/selfwords.npz is missing. Run: uv run python -m hw model prep-self")
            items, ckpt = npz_items(MODEL / "selfwords.npz"), MODEL / "devanagari-self.ckpt"
        else:
            from hw.model.data import owner_items
            items = owner_items(a.sessions, "devanagari") if a.sessions.exists() else []
            if len(items) < MIN_HINDI:
                sys.exit(f"Error: {len(items)} Hindi samples. Write more on the iPad first (hw serve).")
            ckpt = MODEL / "devanagari.ckpt"
        init = MODEL / "finetune.best.ckpt"
        if not init.exists():
            sys.exit("Error: data/model/finetune.best.ckpt is missing. Model H starts from model A: train it first.")
        if a.stage == "finetune" and (MODEL / "devanagari-cpar.best.ckpt").exists():
            init = MODEL / "devanagari-cpar.best.ckpt"  # validation 0.39 against 0.92 from model A (2026-12-02)
        if a.stage == "finetune" and (MODEL / "devanagari-fonts.best.ckpt").exists():
            init = MODEL / "devanagari-fonts.best.ckpt"
        if a.stage == "finetune" and (MODEL / "devanagari-self.best.ckpt").exists():
            init = MODEL / "devanagari-self.best.ckpt"
        if a.stage == "self":
            init = MODEL / "devanagari-fonts.best.ckpt"
            if not init.exists():
                sys.exit("Error: data/model/devanagari-fonts.best.ckpt is missing. Run the fonts stage first.")
        if a.stage == "fonts":
            init = MODEL / "devanagari-cpar.best.ckpt"
            if not init.exists():
                sys.exit("Error: data/model/devanagari-cpar.best.ckpt is missing. Run the devanagari pretrain stage first.")
    else:
        if a.stage == "fonts":
            sys.exit("Error: the fonts stage is only for --script devanagari.")
        items = _model_items(a.stage, a.sessions)
        init, ckpt = None, MODEL / f"{a.stage}.ckpt"
        if a.stage == "finetune":
            init = MODEL / "pretrain.best.ckpt"
            if not init.exists():
                sys.exit("Error: data/model/pretrain.best.ckpt is missing. Run the pretrain stage first.")
    device = train.pick_device(items, cfg.sizes, script=a.script) if a.device == "auto" else a.device
    if a.script == "devanagari" and device == "cpu":
        import torch
        torch.set_num_threads(2)  # 0.43 s per step against 0.54 s with 8 threads, which wait at barriers (2026-12-05)
    print(f"{a.stage}: {len(items)} items on {device}. Press Ctrl+C to stop; run again to continue.")
    MODEL.mkdir(parents=True, exist_ok=True)
    r = train.run(items, ckpt, cfg, device, init, a.script)
    print(f"Step {r['step']}, best validation loss {r['best_val_loss']:.3f}")


def cmd_model_speed(a):
    from hw.model.data import owner_items
    from hw.model.train import pick_device
    print(f"Faster device: {pick_device(owner_items(a.sessions), {})}")


CKPT = {"roman": MODEL / "finetune.best.ckpt", "devanagari": MODEL / "devanagari.best.ckpt"}
TRAIN_HINT = {"roman": "Train model A first (uv run python -m hw model train).",
              "devanagari": "Train model H first (uv run python -m hw model train --stage finetune --script devanagari)."}


def _writer(a, script: str = "roman"):
    from hw.model.train import load_model
    ckpt = a.ckpt or CKPT[script]
    if not ckpt.exists():
        sys.exit(f"Error: {ckpt.relative_to(ROOT) if ckpt.is_relative_to(ROOT) else ckpt} is missing. {TRAIN_HINT[script]}")
    return load_model(ckpt)


def _script(text: str) -> str:
    from hw.units import text_script
    try:
        return text_script(text)
    except ValueError as e:
        sys.exit(f"Error: {e}")


MAX_WORDS = 30


CALIBRATION = {"roman": MODEL / "calibration.json", "devanagari": MODEL / "calibration-devanagari.json"}


def _style(script: str = "roman"):
    from hw.model.render import StyleError, load_style
    try:
        style = load_style(ROOT / "data/notebook/stats.json", CALIBRATION[script], script)
    except StyleError as e:
        sys.exit(f"Error: {e}")
    if not CALIBRATION[script].exists():
        print(f"No calibration: run uv run python -m hw model calibrate --script {script}")
    return style


def cmd_write(a):
    import cv2
    from hw.model.data import VocabError
    from hw.model.render import render
    from hw.model.write import write_line
    if not a.text.split():
        sys.exit("Error: no text to write")
    if len(a.text.split()) > MAX_WORDS:  # a long text makes one very wide image and uses GBs of memory
        sys.exit(f"Error: write takes one line of at most {MAX_WORDS} words. Pages come in plan 5.")
    script = _script(a.text)
    style = _style(script)
    net, meta = _writer(a, script)
    try:
        words = write_line(net, meta["norm"], a.text, a.bias, a.seed, style)
    except VocabError as e:
        sys.exit(f"Error: {e}")
    cv2.imwrite(str(a.out), render(words, style, a.seed))
    print(f"Saved {a.out}")


def cmd_page(a):
    import cv2
    import numpy as np
    from hw.model import write
    from hw.model.data import VocabError
    from hw.model.page import LINES, MAX_PAGES, NEAT_SIZE, WORDS_PER_PAGE, Edit, layout, tokens
    from hw.model.render import render_page
    from hw.model.strike import Drafts, pick_shape, plan_edits
    f = Path(a.text)
    text = f.read_text(encoding="utf-8") if f.suffix == ".txt" and f.is_file() else a.text
    toks = tokens(text)
    n = sum(t is not None for t in toks)
    if not n:
        sys.exit("Error: no text to write")
    lines = toks.count(None) + 1
    script = _script(text)
    if n > MAX_PAGES * WORDS_PER_PAGE or lines > MAX_PAGES * LINES:  # stop before the model loads
        sys.exit(f"Error: {n} words on {lines} lines is more than {MAX_PAGES} pages "
                 f"(about {MAX_PAGES * WORDS_PER_PAGE} words or {MAX_PAGES * LINES} lines)")
    from hw.model.data import encode
    try:  # a bad character stops here, not after minutes of writing
        encode("".join(t for t in toks if t is not None), script)
    except VocabError as e:
        sys.exit(f"Error: {e}")
    style = _style(script)
    strikes = not (a.neat or a.no_strikes)
    corpus = ROOT / f"data/corpus/{script}.txt"
    if strikes and not corpus.exists():
        print("No corpus, so no strike-outs. Run: uv run python -m hw corpus")
        strikes = False
    rng = np.random.default_rng(a.seed)
    drafts = None
    if strikes:
        stories = corpus.with_name(f"{script}-stories.txt")
        texts = [corpus.read_text(encoding="utf-8")] + ([stories.read_text(encoding="utf-8")] if stories.exists() else [])
        drafts = Drafts.train("\n".join(texts), script)
    plan = plan_edits(toks, style, drafts, rng, strikes)
    net, meta = _writer(a, script)
    size = NEAT_SIZE if a.neat else 1.0
    count = [0]

    def word(t: str):
        count[0] += 1
        seed = None if a.seed is None else a.seed * 1000 + count[0]
        return write.make_word(net, meta["norm"], t, a.bias, seed, style, rng, size)

    items, i, struck = [], 0, 0
    try:
        while i < len(plan):
            t = plan[i]
            if isinstance(t, tuple):
                shape = pick_shape(style, rng, " ".join(t[1]))
                drafts = [word(d) for d in t[1]]
                struck += len(drafts)
                if t[0] == "above":
                    above = [word(x) for x in plan[i + 1:i + 1 + t[2]]]
                    items.append(Edit(drafts, above, shape=shape))
                    i += 1 + t[2]
                    continue
                items.append(Edit(drafts, [], tight=t[0] == "start", shape=shape))
            else:
                items.append(None if t is None else word(t))
            i += 1
    except VocabError as e:
        sys.exit(f"Error: {e}")
    pages = layout(items, style, rng, a.neat)
    for k, page in enumerate(pages, 1):
        out = a.out if k == 1 else a.out.with_name(f"{a.out.stem}-{k}{a.out.suffix}")
        cv2.imwrite(str(out), render_page(page, style, None if a.seed is None else a.seed * 100 + k))
        print(f"Saved {out}")
    print(f"{struck} struck-out words")
    flawed = sum(x.hit_limit for x in items if x is not None and not isinstance(x, Edit))
    if flawed:
        print(f"{flawed} words stopped at the step limit or failed the spelling check")


def cmd_model_probe(a):
    from hw.model.probe import probe, probe_words, weak_units
    from hw.model.write import MAX_POINTS_PER_CHAR, generate, spelled_ok
    net, meta = _writer(a, a.script)
    text = (a.corpus / f"{a.script}.txt").read_text(encoding="utf-8")
    if (a.corpus / f"{a.script}-stories.txt").exists():
        text += "\n" + (a.corpus / f"{a.script}-stories.txt").read_text(encoding="utf-8")
    targets = wanted(count(text, a.script), 1, DEFAULT_TOP[1], a.script)
    words = probe_words(text, a.script, targets)
    n = len({w for ws in words.values() for w in ws})
    print(f"Model H writes {n} test words for {len(targets)} aksharas, once each...")

    def spelled(w: str) -> bool:
        trace: list[int] = []
        off = generate(net, meta["norm"], w + " ", a.bias, a.seed, trace=trace)
        return spelled_ok(trace, len(w)) and len(off) < MAX_POINTS_PER_CHAR * (len(w) + 1)
    weak = weak_units(probe(words, spelled))
    out = MODEL / f"weak-{a.script}.json"
    out.write_text(json.dumps({"units": [u[0] for u in weak]}, ensure_ascii=False), encoding="utf-8")
    k = rebuild_prompts(a.corpus, a.sessions, a.prompts, [a.script])
    print(f"{len(weak)} of {len(targets)} aksharas are weak: {' '.join(u[0] for u in weak[:30])}")
    print(f"Saved {out.relative_to(ROOT)}. {k} prompts now ask only for the weak aksharas.")


def cmd_model_sheet(a):
    import cv2
    import numpy as np
    from hw.model.render import render
    from hw.model.write import sheet_words, write_line
    style = _style(a.script)
    net, meta = _writer(a, a.script)
    imgs, limit = [], 0
    for word in sheet_words(a.sessions, a.script):
        for seed in range(3):
            words = write_line(net, meta["norm"], word, a.bias, seed, style)
            limit += words[0].hit_limit
            img = render(words, style, seed)
            ys, xs = np.nonzero(img.min(2) < 200)  # crop to the ink, so the word fills the tile
            if len(ys):
                img = img[max(ys.min() - 8, 0):ys.max() + 8, max(xs.min() - 8, 0):xs.max() + 8]
            imgs.append((word, img))
    # One scale for every tile (0.7: a 156 px line gap becomes 110 px): a zoom per tile made short
    # words look written with a thick pen. Only a word too big for the tile is made smaller.
    fit = [min(340 / img.shape[1], 110 / img.shape[0]) for _, img in imgs]
    common = 0.7
    tiles = []
    for i in range(0, len(imgs), 3):
        row = []
        for (word, img), f in zip(imgs[i:i + 3], fit[i:i + 3]):
            tile = np.full((140, 360, 3), 255, np.uint8)
            k = min(common, f)
            small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            tile[5:5 + small.shape[0], 10:10 + small.shape[1]] = small
            cv2.putText(tile, word, (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
            row.append(tile)
        tiles.append(np.hstack(row))
    cv2.imwrite(str(a.out), np.vstack(tiles))
    print(f"Saved {a.out}. {limit} of {3 * len(tiles)} tries stopped at the step limit (0 is correct).")


def cmd_model_calibrate(a):
    import json
    import numpy as np
    from hw.model.calibrate import calibrate, measure_word, shear
    from hw.model.write import sheet_words, write_word
    if not a.stats.exists() or "roman" not in json.loads(a.stats.read_text()):
        sys.exit("Error: no Roman notebook stats. Run: uv run python -m hw notebook stats")
    stats = json.loads(a.stats.read_text())
    if a.script not in stats:
        print(f"No {a.script} notebook stats yet: the English values are used.")
    target = stats.get(a.script, stats["roman"])
    a.out = a.out or CALIBRATION[a.script]
    net, meta = _writer(a, a.script)
    words = [write_word(net, meta["norm"], w, a.bias, seed)[0] for w in sheet_words(a.sessions, a.script)
             for seed in range(3)]
    before = [measure_word(w) for w in words]
    try:
        c = calibrate(before, target)
    except ValueError as e:
        sys.exit(f"Error: {e}")
    after = [measure_word(shear([s * c["x_scale"] for s in w], c["shear_deg"])) for w in words]
    med = lambda m: np.nanmedian([v for v in m if v[0] > 0], axis=0).tolist()  # noqa: E731
    c |= {"target": [float(np.median(target["x_height"])), float(np.median(target["slant"]))],
          "measured": med(before), "after": med(after)}
    a.out.write_text(json.dumps(c, indent=1))
    print(f"{'':10}{'notebook':>10}{'before':>10}{'after':>10}")
    for i, name in enumerate(("x-height", "slant")):
        print(f"{name:10}{c['target'][i]:10.3f}{c['measured'][i]:10.3f}{c['after'][i]:10.3f}")
    print(f"Size x{c['x_scale']:.2f}, shear {c['shear_deg']:+.1f} degrees. Saved {a.out}")


def main():
    p = argparse.ArgumentParser(prog="hw")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus"); c.add_argument("--articles", type=int, default=300); c.set_defaults(f=cmd_corpus)
    c = sub.add_parser("corpus-stories", help="everyday Hindi from Premchand on Wikisource")
    c.set_defaults(f=cmd_corpus_stories)
    c = sub.add_parser("prompts"); c.add_argument("--out", type=Path, default=ROOT / "collector/prompts.json"); c.set_defaults(f=cmd_prompts)
    c.add_argument("--scripts", nargs="+", choices=SCRIPTS, default=list(SCRIPTS), help="for example: --scripts roman")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c = sub.add_parser("coverage"); c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions"); c.set_defaults(f=cmd_coverage)
    c = sub.add_parser("serve"); c.add_argument("--port", type=int, default=8000); c.set_defaults(f=cmd_serve)
    for name in ("prompts", "serve"):
        sub.choices[name].add_argument("--need", type=int, default=3, help="samples wanted per letter, pair and triplet")
        sub.choices[name].add_argument("--capitals", default="", help="Roman capitals to ask for, for example: --capitals T")
        sub.choices[name].add_argument("--capital-letters", type=int, default=0,
                                       help="samples wanted of each Roman capital alone, for example: 15")
    for s in sub.choices.values():
        s.add_argument("--corpus", type=Path, default=ROOT / "data/corpus")
    nb = sub.add_parser("notebook").add_subparsers(dest="ncmd", required=True)
    c = nb.add_parser("import", help="propose word boxes for new pages in the inbox")
    c.add_argument("--inbox", type=Path, default=NOTEBOOK / "inbox")
    c.add_argument("--out", type=Path, default=NOTEBOOK)
    c.add_argument("--script", choices=SCRIPTS, default="roman")
    c.set_defaults(f=cmd_notebook_import)
    c = nb.add_parser("stats", help="measure the checked pages and write stats.json")
    c.add_argument("--data", type=Path, default=NOTEBOOK)
    c.set_defaults(f=cmd_notebook_stats)
    md = sub.add_parser("model").add_subparsers(dest="mcmd", required=True)
    c = md.add_parser("train", help="train model A; run the same command again to continue after a stop")
    c.add_argument("--stage", choices=["pretrain", "fonts", "self", "finetune"], required=True)
    c.add_argument("--steps", type=int, help="stop at this step (default: the stage's value)")
    c.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu",
                   help="cpu: the Apple GPU (mps) runs out of memory on an 8 GB Mac")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.add_argument("--script", choices=["roman", "devanagari"], default="roman",
                   help="devanagari: pretrain = model A on traced CPAR letters, fonts = then on traced font words, "
                        "finetune = on your samples")
    c.set_defaults(f=cmd_model_train)
    c = md.add_parser("prep-cpar", help="trace the CPAR-2012 Devanagari scans into pretraining items for model H")
    c.add_argument("--src", type=Path, default=ROOT / "data/cpar/test/Character_test")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_prep_cpar)
    c = md.add_parser("prep-fonts", help="trace common Hindi words in handwriting-style fonts for model H")
    c.add_argument("--fonts", type=Path, default=ROOT / "data/fonts")
    c.add_argument("--corpus", type=Path, default=ROOT / "data/corpus")
    c.add_argument("--words", type=int, default=100_000, help="most common words, each in 3 fonts (default: all)")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_prep_fonts)
    c = md.add_parser("prep-self", help="model H's own words that OCR reads exactly, for the self stage; run again to continue")
    c.add_argument("--corpus", type=Path, default=ROOT / "data/corpus")
    c.add_argument("--words", type=int, default=6000)
    c.add_argument("--keep", type=int, default=4, help="most kept tries per word")
    c.add_argument("--tries", type=int, default=8, help="tries per word in each round")
    c.add_argument("--workers", type=int, default=1, help="1 is fastest here: parallel workers each ran 3 to 6 times slower (2026-12-06)")
    c.add_argument("--pass", dest="pass_", type=int, default=1, help="2 and later: the same words again with new seeds")
    c.add_argument("--hours", type=float, default=0, help="stop starting new shards after this many hours (0: no limit)")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_prep_self)
    c = md.add_parser("prep-iiit", help="trace the IIIT Hindi handwriting word scans for model H's fonts stage")
    c.add_argument("--src", type=Path, default=ROOT / "data/iiit")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_prep_iiit)
    c = md.add_parser("prep-brush", help="turn the BRUSH zip into pretraining items")
    c.add_argument("--src", type=Path, default=ROOT / "data/brush/brush.zip")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_prep_brush)
    c = md.add_parser("speed", help="time training steps on cpu and mps")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_speed)
    c = md.add_parser("probe", help="find the aksharas model H spells wrong; the prompts then ask only for those")
    c.add_argument("--script", choices=["devanagari"], default="devanagari")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.add_argument("--prompts", type=Path, default=ROOT / "collector/prompts.json")
    c.add_argument("--corpus", type=Path, default=ROOT / "data/corpus")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(f=cmd_model_probe)
    c = md.add_parser("sheet", help="write 20 new words 3 times each, for a check by eye")
    c.add_argument("--script", choices=["roman", "devanagari"], default="roman")
    c.add_argument("--out", type=Path, default=MODEL / "sheet.png")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.set_defaults(f=cmd_model_sheet)
    c = md.add_parser("calibrate", help="match the model's letter size and slant to the notebook")
    c.add_argument("--script", choices=["roman", "devanagari"], default="roman")
    c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions")
    c.add_argument("--stats", type=Path, default=ROOT / "data/notebook/stats.json")
    c.add_argument("--out", type=Path, default=None, help="default: data/model/calibration.json, or calibration-devanagari.json")
    c.set_defaults(f=cmd_model_calibrate)
    c = sub.add_parser("write", help="write one line (at most 30 words) with model A as a PNG")
    c.add_argument("text"); c.add_argument("--out", type=Path, default=Path("word.png"))
    c.add_argument("--seed", type=int); c.set_defaults(f=cmd_write)
    c = sub.add_parser("page", help="write a text or a .txt file as notebook pages (PNG), at most 5 pages")
    c.add_argument("text", help="the text, or a path to a .txt file"); c.add_argument("--out", type=Path, default=Path("page.png"))
    c.add_argument("--seed", type=int); c.add_argument("--neat", action="store_true", help="even gaps, bigger letters, no strike-outs")
    c.add_argument("--no-strikes", action="store_true", help="write no strike-outs"); c.set_defaults(f=cmd_page)
    for c in (md.choices["probe"], md.choices["sheet"], md.choices["calibrate"], sub.choices["write"], sub.choices["page"]):
        c.add_argument("--bias", type=float, default=1.0, help="higher is neater and less varied")
        c.add_argument("--ckpt", type=Path, default=None, help="default: model A or model H, from the script")
    c = sub.add_parser("label", help="correct word boxes and tag strike-outs in a browser")
    c.add_argument("--port", type=int, default=8001); c.set_defaults(f=cmd_label)
    c.add_argument("--data", type=Path, default=NOTEBOOK)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
