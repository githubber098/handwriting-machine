import subprocess
import sys


def test_coverage_on_empty_folder(tmp_path):
    (tmp_path / "corpus").mkdir()
    for s in ("roman", "devanagari", "kannada"):
        (tmp_path / "corpus" / f"{s}.txt").write_text("", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "hw", "coverage", "--sessions", str(tmp_path),
                        "--corpus", str(tmp_path / "corpus")], capture_output=True, text=True)
    assert r.returncode == 0 and "roman" in r.stdout


def test_prompt_stream_mixes_kinds():
    from hw.__main__ import mix
    from hw.prompts import Prompt
    ps = [Prompt(f"r-unit-{i}", "a", "roman", "unit") for i in range(5)] + [Prompt("r-word-0", "ab", "roman", "word")]
    assert [p.kind for p in mix([ps])][:2] == ["unit", "word"]


def test_coverage_bad_file_prints_error(tmp_path):
    (tmp_path / "corpus").mkdir()
    for s in ("roman", "devanagari", "kannada"):
        (tmp_path / "corpus" / f"{s}.txt").write_text("", encoding="utf-8")
    (tmp_path / "hw-session-x.json").write_text("{", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "hw", "coverage", "--sessions", str(tmp_path),
                        "--corpus", str(tmp_path / "corpus")], capture_output=True, text=True)
    assert r.returncode == 1 and "hw-session-x.json" in r.stderr and "Traceback" not in r.stderr


def test_serve_upload_saves_session(tmp_path, monkeypatch):
    import http.server
    import json
    import threading
    import urllib.error
    import urllib.request
    from hw.__main__ import Handler
    monkeypatch.setattr(Handler, "sessions", tmp_path)
    monkeypatch.setattr(Handler, "prompts_out", tmp_path / "no-prompts.json")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/upload"
    sample = {"prompt_id": "p", "text": "in", "script": "roman", "kind": "word", "strokes": [[{"x": 0, "y": 0, "t": 0}]]}
    body = json.dumps({"version": 1, "session_id": "ab12", "samples": [sample]}).encode()
    try:
        assert urllib.request.urlopen(urllib.request.Request(url, data=body)).status == 200
        assert (tmp_path / "hw-session-ab12.json").read_bytes() == body
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=b"junk"))
            assert False, "bad upload accepted"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()


def test_serve_sends_the_chosen_prompt_list(tmp_path, monkeypatch):
    import functools
    import http.server
    import threading
    import urllib.request
    from hw.__main__ import Handler
    chosen = tmp_path / "prompts-kannada.json"
    chosen.write_text('[{"id": "k"}]', encoding="utf-8")
    monkeypatch.setattr(Handler, "prompts_out", chosen)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/prompts.json")
        assert r.read() == chosen.read_bytes() and r.headers["Cache-Control"] == "no-store"
    finally:
        srv.shutdown()


def test_prompts_for_one_script_only(tmp_path):
    import json
    (tmp_path / "roman.txt").write_text("the cat sat on the mat. " * 20, encoding="utf-8")
    out = tmp_path / "prompts.json"
    r = subprocess.run([sys.executable, "-m", "hw", "prompts", "--scripts", "roman", "--out", str(out),
                        "--corpus", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert {p["script"] for p in json.loads(out.read_text(encoding="utf-8"))} == {"roman"}


def test_prompts_leave_out_written_prompts_but_not_written_words(tmp_path):
    import json
    from hw.prompts import build_prompts
    corpus, sessions = tmp_path / "corpus", tmp_path / "sessions"
    corpus.mkdir(); sessions.mkdir()
    text = "the cat sat on the mat. " * 20
    (corpus / "roman.txt").write_text(text, encoding="utf-8")
    done = next(p for p in build_prompts(text, "roman") if p.kind == "number")
    word = next(p for p in build_prompts(text, "roman") if p.kind == "word")
    samples = [{"prompt_id": x.id, "text": x.text, "script": "roman", "kind": x.kind, "strokes": [[{"x": 0, "y": 0, "t": 0}]]}
               for x in (done, word)]
    (sessions / "hw-session-a.json").write_text(json.dumps({"version": 1, "session_id": "a", "samples": samples}), encoding="utf-8")
    out = tmp_path / "prompts.json"
    r = subprocess.run([sys.executable, "-m", "hw", "prompts", "--scripts", "roman", "--out", str(out),
                        "--corpus", str(corpus), "--sessions", str(sessions)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ids = {p["id"] for p in json.loads(out.read_text(encoding="utf-8"))}
    assert done.id not in ids and word.id in ids  # a written word may come again (owner, 2026-12-10)


def test_label_server_saves_and_rejects(tmp_path, monkeypatch):
    import functools
    import http.server
    import json
    import threading
    import urllib.error
    import urllib.request
    from hw.__main__ import ROOT, LabelHandler
    (tmp_path / "labels").mkdir()
    label = {"version": 1, "page": "x.png", "script": "roman", "checked": False, "pitch": 60.0,
             "ruled_ys": [80.0, 140.0], "x0": 30, "x1": 870, "words": [{"x": 1, "y": 2, "w": 3, "h": 4, "strike": None}]}
    (tmp_path / "labels" / "x.json").write_text(json.dumps(label))
    monkeypatch.setattr(LabelHandler, "data", tmp_path)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(LabelHandler, directory=str(ROOT / "labeler")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(body, ctype="application/json", host=None):
        headers = {"Content-Type": ctype} | ({"Host": host} if host else {})
        return urllib.request.urlopen(urllib.request.Request(f"{base}/api/labels/x", data=json.dumps(body).encode(), headers=headers))

    def status(fn):
        try:
            return fn().status
        except urllib.error.HTTPError as e:
            return e.code
    try:
        assert json.loads(urllib.request.urlopen(f"{base}/api/pages").read()) == [{"name": "x", "checked": False}]
        assert status(lambda: post({**label, "checked": True})) == 200
        assert json.loads((tmp_path / "labels" / "x.json").read_text())["checked"] is True
        bad = {**label, "words": [{**label["words"][0], "strike": "wavy"}]}
        assert status(lambda: post(bad)) == 400
        # Another web page in the browser must not be able to change labels (CSRF, DNS rebinding).
        assert status(lambda: post(label, ctype="text/plain")) == 415
        assert status(lambda: post(label, host="evil.example:8001")) == 403
        assert status(lambda: urllib.request.urlopen(f"{base}/api/labels/..%2Fx")) in (400, 404)
    finally:
        srv.shutdown()


def test_train_runs_on_cpu_unless_told_otherwise(monkeypatch):
    import sys
    import hw.__main__ as m
    got = {}
    monkeypatch.setattr(m, "cmd_model_train", lambda a: got.setdefault("device", a.device))
    monkeypatch.setattr(sys, "argv", ["hw", "model", "train", "--stage", "pretrain"])
    m.main()
    assert got["device"] == "cpu"  # the Apple GPU runs out of memory on an 8 GB Mac


def test_write_with_no_text_is_a_clear_error(monkeypatch):
    import sys
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(sys, "argv", ["hw", "write", "   "])
    with pytest.raises(SystemExit, match="no text"):
        m.main()


def test_write_refuses_more_than_one_line_of_words(monkeypatch):
    import sys
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(sys, "argv", ["hw", "write", " ".join(["word"] * 31)])
    with pytest.raises(SystemExit, match="30 words"):
        m.main()


def test_rebuild_puts_capital_prompts_first(tmp_path):
    import json
    from hw.__main__ import rebuild_prompts
    (tmp_path / "roman.txt").write_text("the tree took two tall toys. Tom ran to the tree. a cat sat on the mat.")
    out = tmp_path / "prompts.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["roman"], need=1, capitals="T")
    texts = [p["text"] for p in json.loads(out.read_text())]
    assert texts[0][0] == "T" and sum(t[0] == "T" and " " not in t for t in texts) >= 5


def test_rebuild_puts_capital_letter_prompts_first(tmp_path):
    import json
    from hw.__main__ import rebuild_prompts
    (tmp_path / "roman.txt").write_text("the tree took two tall toys. Tom ran to the tree. a cat sat on the mat.")
    out = tmp_path / "prompts.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["roman"], need=1, capital_letters=2)
    texts = [p["text"] for p in json.loads(out.read_text())]
    assert texts[:3] == ["A A", "B B", "C C"] and "Z Z" in texts


def test_too_long_text_stops_first(monkeypatch):
    import sys
    import pytest
    import hw.__main__ as m
    from hw.model.page import MAX_PAGES, WORDS_PER_PAGE
    monkeypatch.setattr(m, "_writer", lambda a: pytest.fail("the model was loaded"))
    monkeypatch.setattr(sys, "argv", ["hw", "page", " ".join(["word"] * (MAX_PAGES * WORDS_PER_PAGE + 1))])
    with pytest.raises(SystemExit, match="pages"):
        m.main()


def test_page_writes_one_file_per_page(tmp_path, monkeypatch):
    import sys
    import numpy as np
    import hw.__main__ as m
    import hw.model.write as w
    from hw.model.render import Style, Word
    style = Style(thickness=np.array([0.05]), gap=np.array([0.5]), baseline_offset=np.array([0.0]),
                  ink_bgr=(95.0, 67.0, 64.0), ink_sd=8.0, right_end=np.array([0.2]))
    monkeypatch.setattr(m, "_writer", lambda *a: (None, {"norm": [0, 0, 1, 1]}))
    monkeypatch.setattr(m, "_style", lambda *a: style)
    monkeypatch.setattr(w, "make_word", lambda *a, **k: Word([np.array([[0, 0], [1.0, -0.4]])], [0.05]))
    text = tmp_path / "t.txt"
    text.write_text("\n".join(["word"] * 40))
    monkeypatch.setattr(sys, "argv", ["hw", "page", str(text), "--out", str(tmp_path / "p.png"), "--seed", "0"])
    m.main()
    assert sorted(f.name for f in tmp_path.glob("p*.png")) == ["p-2.png", "p.png"]


def test_many_short_lines_stop_first(monkeypatch, tmp_path):
    import sys
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(m, "_writer", lambda a: pytest.fail("the model was loaded"))
    text = tmp_path / "t.txt"
    text.write_text("\n".join(["word"] * 200))
    monkeypatch.setattr(sys, "argv", ["hw", "page", str(text)])
    with pytest.raises(SystemExit, match="pages"):
        m.main()


def test_model_h_pretrain_needs_the_cpar_file(monkeypatch, tmp_path):
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(m, "MODEL", tmp_path)
    monkeypatch.setattr(sys, "argv", ["hw", "model", "train", "--stage", "pretrain", "--script", "devanagari"])
    with pytest.raises(SystemExit, match="cpar.npz is missing. Run: uv run python -m hw model prep-cpar"):
        m.main()


def test_model_h_finetune_starts_from_the_cpar_stage(monkeypatch, tmp_path):
    import hw.__main__ as m
    import hw.model.data as data
    import hw.model.train as train
    for name in ("finetune.best.ckpt", "devanagari-cpar.best.ckpt"):
        (tmp_path / name).write_bytes(b"")
    got = {}
    monkeypatch.setattr(m, "MODEL", tmp_path)
    monkeypatch.setattr(data, "owner_items", lambda *a: [object()] * 60)
    monkeypatch.setattr(train, "run", lambda items, ckpt, cfg, device, init, script:
                        got.update(init=init, ckpt=ckpt) or {"step": 1, "best_val_loss": 0.0})
    monkeypatch.setattr(sys, "argv", ["hw", "model", "train", "--stage", "finetune", "--script", "devanagari"])
    m.main()
    assert got == {"init": tmp_path / "devanagari-cpar.best.ckpt", "ckpt": tmp_path / "devanagari.ckpt"}


def test_model_h_needs_samples(monkeypatch, tmp_path):
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(sys, "argv", ["hw", "model", "train", "--stage", "finetune", "--script", "devanagari",
                                      "--sessions", str(tmp_path)])
    with pytest.raises(SystemExit, match="0 Hindi samples"):
        m.main()


def test_cli_mixed_text_errors(monkeypatch):
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(m, "_writer", lambda *a: pytest.fail("the model must not load"))
    monkeypatch.setattr(sys, "argv", ["hw", "write", "नमस्ते hello"])
    with pytest.raises(SystemExit, match="mixes scripts"):
        m.main()


def test_cli_hindi_needs_model_h(monkeypatch, tmp_path):
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(m, "CKPT", {"roman": tmp_path / "a.ckpt", "devanagari": tmp_path / "none.ckpt"})
    monkeypatch.setattr(m, "_style", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["hw", "write", "नमस्ते"])
    with pytest.raises(SystemExit, match="Train model H first"):
        m.main()


def test_rebuild_reads_the_stories_file(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    (tmp_path / "devanagari.txt").write_text("राम घर गया। " * 5, encoding="utf-8")
    (tmp_path / "devanagari-stories.txt").write_text("सीता किताब पढ़ती। " * 5, encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["devanagari"], weak_dir=tmp_path)
    assert any("किताब" in p["text"] for p in json.loads(out.read_text(encoding="utf-8")))


def test_page_bad_character_stops_before_the_model(monkeypatch, tmp_path):
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(m, "_writer", lambda *a: pytest.fail("the model must not load"))
    monkeypatch.setattr(m, "_style", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["hw", "page", "राम ने कहा “चलो”", "--no-strikes", "--out", str(tmp_path / "p.png")])
    with pytest.raises(SystemExit, match="cannot write these characters: “ ”"):
        m.main()


def test_rebuild_asks_for_the_danda(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    (tmp_path / "devanagari.txt").write_text("राम घर गया। " * 5, encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["devanagari"], weak_dir=tmp_path)
    assert json.loads(out.read_text(encoding="utf-8"))[0]["text"] == "। । ।"


def test_rebuild_gives_hindi_words_not_pairs(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    (tmp_path / "devanagari.txt").write_text("राम घर गया और सीता किताब पढ़ती रही। " * 5, encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["devanagari"], weak_dir=tmp_path)
    kinds = {p["kind"] for p in json.loads(out.read_text(encoding="utf-8"))[1:]}
    assert "word" in kinds and not kinds & {"unit", "pair"}


def test_rebuild_after_a_probe_asks_only_for_weak_aksharas(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    (tmp_path / "devanagari.txt").write_text("राम घर गया। सीता किताब पढ़ती। " * 5, encoding="utf-8")
    (tmp_path / "weak-devanagari.json").write_text(json.dumps({"units": ["घ"]}), encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["devanagari"], weak_dir=tmp_path)
    texts = [p["text"] for p in json.loads(out.read_text(encoding="utf-8"))][1:]
    assert texts and all("घ" in t for t in texts)


def test_probe_without_model_h_says_train_first(monkeypatch, tmp_path):
    import pytest
    import hw.__main__ as m
    monkeypatch.setattr(sys, "argv", ["hw", "model", "probe", "--ckpt", str(tmp_path / "none.ckpt")])
    with pytest.raises(SystemExit, match="Train model H first"):
        m.main()


def test_rebuild_stops_at_the_word_cap(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    (tmp_path / "devanagari.txt").write_text("राम घर गया। सीता किताब पढ़ती। " * 20, encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["devanagari"], weak_dir=tmp_path, max_words=5)
    assert 0 < sum(len(p["text"].split()) for p in json.loads(out.read_text(encoding="utf-8"))) <= 5


def test_rare_weak_letters_and_owner_notes_become_targets(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    common = "राम घर गया। " * 50
    (tmp_path / "devanagari.txt").write_text(common + "साधु भक्ति करता। " * 3, encoding="utf-8")
    (tmp_path / "weak-devanagari.json").write_text(json.dumps(
        {"units": ["धु"], "feedback": [{"word": "भक्ति", "letters": ["क्ति"], "note": "wrong"}]}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["devanagari"], weak_dir=tmp_path)
    texts = [p["text"] for p in json.loads(out.read_text(encoding="utf-8"))]
    assert any("धु" in t for t in texts) and any("क्ति" in t for t in texts)


def test_a_batch_counts_the_words_sent_since_it_began(tmp_path):
    import json
    import os
    corpus, sessions = tmp_path / "corpus", tmp_path / "sessions"
    corpus.mkdir(); sessions.mkdir()
    (corpus / "devanagari.txt").write_text("राम घर गया। सीता किताब पढ़ती। मोहन जल्दी आया। " * 20, encoding="utf-8")
    out = tmp_path / "p.json"
    out.with_suffix(".fixed").write_text("batch", encoding="utf-8")
    os.utime(out.with_suffix(".fixed"), (1, 1))  # the batch began long ago
    sample = {"prompt_id": "devanagari-word-x", "text": "राम घर", "script": "devanagari", "kind": "word",
              "strokes": [[{"x": 0, "y": 0, "t": 0}]]}
    (sessions / "hw-session-a.json").write_text(json.dumps({"version": 1, "session_id": "a", "samples": [sample]}),
                                               encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "hw", "prompts", "--scripts", "devanagari", "--out", str(out), "--corpus",
                        str(corpus), "--sessions", str(sessions), "--max-words", "4"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "2 words left" in r.stdout
    assert sum(len(p["text"].split()) for p in json.loads(out.read_text(encoding="utf-8"))) <= 2


def test_kannada_prompts_leave_out_one_article_names_and_split_case_endings(tmp_path):
    from hw.__main__ import rebuild_prompts
    import json
    far = ["ಮನೆಯಲ್ಲಿ ಇದ್ದರು"] + ["ಬೇರೆ ಸಾಲು"] * 12  # ಮನೆಯಲ್ಲಿ in lines far apart
    lines = ["ಸ್ಟಾನಿಸ್ಲಾವಸ್ಕಿ ನಾಟಕ"] * 4 + far * 3
    for i, y in ((5, 1896), (20, 1900), (35, 2001)):  # ರಲ್ಲಿ in lines far apart, always after a number
        lines.insert(i, f"{y} ರಲ್ಲಿ ಬಂದರು")
    (tmp_path / "kannada.txt").write_text("\n".join(lines), encoding="utf-8")
    out = tmp_path / "p.json"
    rebuild_prompts(tmp_path, tmp_path / "none", out, ["kannada"], weak_dir=tmp_path)
    texts = {p["text"] for p in json.loads(out.read_text(encoding="utf-8"))}
    assert "ಮನೆಯಲ್ಲಿ" in texts and "ಸ್ಟಾನಿಸ್ಲಾವಸ್ಕಿ" not in texts and "ರಲ್ಲಿ" not in texts
