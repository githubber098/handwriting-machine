import json


def test_a_fixed_note_moves_to_archived_with_the_date(tmp_path):
    from hw.model.notes import archive_fixed
    path = tmp_path / "weak-devanagari.json"
    path.write_text(json.dumps({"units": ["धु"], "feedback": [{"word": "सेवा", "letters": ["से"]},
                                                             {"word": "महिला", "letters": ["हि"]}]}), encoding="utf-8")
    assert archive_fixed(path, lambda w: w == "सेवा", today="2026-12-11") == ["सेवा"]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [n["word"] for n in data["feedback"]] == ["महिला"] and data["units"] == ["धु"]
    assert data["archived"] == [{"word": "सेवा", "letters": ["से"], "archived": "2026-12-11"}]
    assert archive_fixed(path, lambda w: False) == []  # nothing fixed: the file stays the same
