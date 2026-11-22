from hw.corpus import fetch_corpus


def test_fetch_joins_extracts_and_stops_at_n():
    page = {"query": {"pages": {str(i): {"extract": f"text {i}"} for i in range(20)}}}
    calls = []

    def fake_get(url, params):
        calls.append(url)
        return page

    text = fetch_corpus("kannada", 30, get=fake_get)
    assert calls[0].startswith("https://kn.wikipedia.org/w/api.php")
    assert len(calls) == 2 and text.count("text") == 30
