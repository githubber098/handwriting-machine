"""The English page must not change because of the Hindi work (Hindi spec, section 8)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/model/english-reference.png"
TEXT = "The quick brown fox jumps over the lazy dog. My sister wrote two letters to our grandmother last week."


@pytest.mark.skipif(not (ROOT / "data/model/finetune.best.ckpt").exists() or not REF.exists(),
                    reason="needs model A and the saved English reference page")
def test_english_page_is_unchanged(tmp_path):
    out = tmp_path / "now.png"
    subprocess.run([sys.executable, "-m", "hw", "page", TEXT, "--seed", "7", "--out", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    assert out.read_bytes() == REF.read_bytes()
