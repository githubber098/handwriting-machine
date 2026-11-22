"""Command line: python -m hw corpus | prompts | coverage | serve."""
import argparse
import functools
import http.server
import subprocess
import sys
from itertools import chain, zip_longest
from pathlib import Path

from hw.corpus import fetch_corpus
from hw.coverage import coverage
from hw.ngrams import count
from hw.prompts import build_prompts, write_prompts
from hw.sessions import SessionError, load_sessions, save_upload
from hw.units import SCRIPTS

ROOT = Path(__file__).resolve().parent.parent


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


def cmd_prompts(a):
    per = [build_prompts((a.corpus / f"{s}.txt").read_text(encoding="utf-8"), s) for s in a.scripts]
    out = mix(per)
    write_prompts(out, a.out)
    print(f"{len(out)} prompts written to {a.out}")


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


class Handler(http.server.SimpleHTTPRequestHandler):
    """Serves the page, and takes POST /upload from the Send to Mac button."""
    sessions = ROOT / "data/sessions"

    def end_headers(self):
        # Safari must not keep an old prompts.json or app.js after a change.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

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
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


def cmd_serve(a):
    # The .local name stays the same when the IP changes, so Safari keeps the same saved session.
    name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    print(f"Open this address in iPad Safari: http://{name or '<your Mac name>'}.local:{a.port}")
    print("Press Ctrl+C to stop.")
    handler = functools.partial(Handler, directory=str(ROOT / "collector"))
    http.server.ThreadingHTTPServer(("0.0.0.0", a.port), handler).serve_forever()


def main():
    p = argparse.ArgumentParser(prog="hw")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus"); c.add_argument("--articles", type=int, default=300); c.set_defaults(f=cmd_corpus)
    c = sub.add_parser("prompts"); c.add_argument("--out", type=Path, default=ROOT / "collector/prompts.json"); c.set_defaults(f=cmd_prompts)
    c.add_argument("--scripts", nargs="+", choices=SCRIPTS, default=list(SCRIPTS), help="for example: --scripts roman")
    c = sub.add_parser("coverage"); c.add_argument("--sessions", type=Path, default=ROOT / "data/sessions"); c.set_defaults(f=cmd_coverage)
    c = sub.add_parser("serve"); c.add_argument("--port", type=int, default=8000); c.set_defaults(f=cmd_serve)
    for s in sub.choices.values():
        s.add_argument("--corpus", type=Path, default=ROOT / "data/corpus")
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
