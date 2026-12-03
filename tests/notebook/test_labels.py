import json

import cv2
import numpy as np
import pytest

from hw.notebook.labels import LabelError, import_pages, load_label
from tests.notebook import synth


def _inbox(tmp_path, **pages):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for name, img in pages.items():
        cv2.imwrite(str(inbox / f"{name}.png"), img)
    return inbox


def _page4():
    ink, base = synth.word()
    return synth.page(words=[(2, 100 + i * 120, ink, base, 0) for i in range(4)])


def test_import_writes_page_and_label(tmp_path):
    out = tmp_path / "nb"
    assert import_pages(_inbox(tmp_path, x=_page4()), out, "roman") == ["x"]
    assert (out / "pages" / "x.png").exists()
    label = load_label(out / "labels" / "x.json")
    assert label["checked"] is False and len(label["words"]) == 4 and label["script"] == "roman"


def test_import_never_overwrites_a_label(tmp_path):
    out, inbox = tmp_path / "nb", _inbox(tmp_path, x=_page4())
    import_pages(inbox, out, "roman")
    path = out / "labels" / "x.json"
    data = json.loads(path.read_text())
    data["checked"] = True
    path.write_text(json.dumps(data))
    assert import_pages(inbox, out, "roman") == []
    assert load_label(path)["checked"] is True


def test_import_continues_after_bad_page(tmp_path):
    inbox = _inbox(tmp_path, blank=np.full((500, 700, 3), 255, np.uint8), good=_page4())
    assert import_pages(inbox, tmp_path / "nb", "roman") == ["good"]


def test_bad_strike_value_names_word(tmp_path):
    out = tmp_path / "nb"
    import_pages(_inbox(tmp_path, x=_page4()), out, "roman")
    path = out / "labels" / "x.json"
    data = json.loads(path.read_text())
    data["words"][0]["strike"] = "wavy"
    path.write_text(json.dumps(data))
    with pytest.raises(LabelError, match="word 0"):
        load_label(path)


def test_import_makes_safe_page_names(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    cv2.imwrite(str(inbox / "Scanned Document.png"), _page4())
    assert import_pages(inbox, tmp_path / "nb", "roman") == ["Scanned-Document"]


def test_import_stops_a_grey_scan(tmp_path, capsys):
    grey = cv2.cvtColor(cv2.cvtColor(_page4(), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert import_pages(_inbox(tmp_path, g=grey), tmp_path / "nb", "roman") == []
    assert "Color" in capsys.readouterr().out


def test_word_text_must_be_text(tmp_path):
    import pytest
    from hw.notebook.labels import LabelError, check_label
    label = {"version": 1, "page": "p.png", "script": "devanagari", "checked": False, "pitch": 50.0,
             "ruled_ys": [10.0], "x0": 0, "x1": 100, "words": [{"x": 1, "y": 1, "w": 5, "h": 5, "strike": None, "text": "राम"}]}
    assert check_label(label, "p.json")["words"][0]["text"] == "राम"
    label["words"][0]["text"] = 5
    with pytest.raises(LabelError, match="word 0: text"):
        check_label(label, "p.json")


def test_hindi_import_uses_the_ocr_words(tmp_path, monkeypatch):
    import hw.notebook.labels as labels
    seen = {}

    def fake_ocr(png, lang):
        seen["lang"], seen["png"] = lang, png.exists()
        return [{"text": "राम", "box": [80, 0, 600, 2000]}]  # one word over all the ink
    monkeypatch.setattr(labels, "read_words", fake_ocr)
    out = tmp_path / "nb"
    import_pages(_inbox(tmp_path, x=_page4()), out, "devanagari")
    words = load_label(out / "labels" / "x.json")["words"]
    assert seen == {"lang": "hi-IN", "png": True}  # OCR reads the saved, flattened page
    assert [w["text"] for w in words] == ["राम"]


def test_hindi_import_falls_back_to_the_gap_rule_without_ocr(tmp_path, monkeypatch, capsys):
    import hw.notebook.labels as labels
    from hw.notebook.ocr import OcrError

    def no_ocr(png, lang):
        raise OcrError("swiftc not found")
    monkeypatch.setattr(labels, "read_words", no_ocr)
    out = tmp_path / "nb"
    import_pages(_inbox(tmp_path, x=_page4()), out, "devanagari")
    assert len(load_label(out / "labels" / "x.json")["words"]) == 4
    assert "swiftc not found" in capsys.readouterr().out
