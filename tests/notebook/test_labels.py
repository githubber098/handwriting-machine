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
