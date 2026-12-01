from hw.units import units, script_of


def test_roman_letters_and_digits():
    assert units("in2") == ["i", "n", "2"]


def test_devanagari_conjuncts_stay_together():
    assert units("क्षत्रिय") == ["क्ष", "त्रि", "य"]
    assert units("कर्म") == ["क", "र्म"]


def test_kannada_conjuncts_stay_together():
    # The plain grapheme split gives ['ಕ','ನ್','ನ','ಡ']; units must merge after the virama.
    assert units("ಕನ್ನಡ") == ["ಕ", "ನ್ನ", "ಡ"]
    assert units("ಸ್ತ್ರೀ") == ["ಸ್ತ್ರೀ"]
    assert units("ಧರ್ಮ") == ["ಧ", "ರ್ಮ"]


def test_word_final_virama_stays_alone():
    assert units("ಬಸ್") == ["ಬ", "ಸ್"]


def test_zwnj_after_virama_blocks_merge():
    assert units("क्‌ष") == ["क्‌", "ष"]


def test_script_of():
    assert script_of("a") == "roman" and script_of("क") == "devanagari"
    assert script_of("ಕ") == "kannada" and script_of(",") is None


import pytest  # noqa: E402

from hw.units import text_script  # noqa: E402


@pytest.mark.parametrize("text,script", [("कक्षा 5 में", "devanagari"), ("कक्षा ५", "devanagari"),
                                         ("hello", "roman"), ("123 ...", "roman"), ("।", "devanagari")])
def test_text_script(text, script):
    assert text_script(text) == script


def test_text_script_mixed():
    with pytest.raises(ValueError, match="mixes scripts"):
        text_script("नमस्ते hello")
