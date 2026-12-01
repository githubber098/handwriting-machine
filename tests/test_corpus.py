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


def test_wikisource_keeps_hindi_paragraphs_only():
    from hw.corpus import fetch_wikisource
    html = ('<div><p>राम घर गया और उसने खाना खाया।<sup class="reference">[1]</sup></p>'
            '<p>This paragraph is English and is dropped.</p>'
            '<h2>शीर्षक<span>[सम्पादन]</span></h2><p>सीता ने किताब पढ़ी।</p></div>')
    text = fetch_wikisource(["क"], get=lambda url, params: {"parse": {"text": html}})
    assert text.split("\n") == ["राम घर गया और उसने खाना खाया।", "सीता ने किताब पढ़ी।"]


def test_story_titles_follow_continue_and_prefer_stories():
    from hw.corpus import story_titles
    replies = iter([
        {"continue": {"plcontinue": "x"}, "query": {"pages": {"1": {"links": [{"ns": 0, "title": "गोदान"}]}}}},
        {"query": {"pages": {"1": {"links": [{"ns": 0, "title": "नव-निधि/धोखा"}]}}}},
    ])
    assert story_titles(get=lambda url, params: next(replies)) == ["नव-निधि/धोखा", "गोदान"]
