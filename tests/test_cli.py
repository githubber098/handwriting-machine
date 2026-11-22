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
