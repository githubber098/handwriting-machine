"""Download plain text from random Wikipedia articles, to count letters, pairs and triplets."""
import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

import certifi

from hw.units import Script

WIKI = {"roman": "en", "devanagari": "hi", "kannada": "kn"}
PER_REQUEST = 20
# python.org Python has no CA certificates by default, so use certifi.
SSL = ssl.create_default_context(cafile=certifi.where())


def requests_get(url: str, params: dict, tries: int = 5) -> dict:
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "hw-corpus/0.1 (personal handwriting project)"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30, context=SSL) as r:
                time.sleep(1)  # Wikimedia limits fast clients
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 5 * (i + 1)))
    raise RuntimeError("unreachable")


def fetch_corpus(script: Script, n_articles: int, get=requests_get) -> str:
    url = f"https://{WIKI[script]}.wikipedia.org/w/api.php"
    texts: list[str] = []
    for _ in range(n_articles * 2):  # TextExtracts may return fewer full extracts than pages
        if len(texts) >= n_articles:
            break
        params = {"action": "query", "generator": "random", "grnnamespace": 0, "grnlimit": PER_REQUEST,
                  "prop": "extracts", "explaintext": 1, "exintro": 1, "exlimit": "max", "format": "json"}
        pages = get(url, params).get("query", {}).get("pages", {})
        if not pages:
            break
        texts += [p["extract"] for p in pages.values() if p.get("extract")]
    return "\n".join(texts[:n_articles])


WIKISOURCE = "https://hi.wikisource.org/w/api.php"
AUTHOR = "लेखक:प्रेमचंद"  # Premchand (died 1936): public domain in India
HINDI_SHARE = 0.8  # a kept paragraph has at least this share of Devanagari letters


def _hindi_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("ऀ" <= c <= "ॿ" for c in letters) / len(letters) if letters else 0.0


def fetch_wikisource(titles: list[str], get=requests_get) -> str:
    """The Hindi paragraphs of the Wikisource pages, one per line (Hindi spec 5.1)."""
    import html
    import re
    out = []
    for t in titles:
        page = get(WIKISOURCE, {"action": "parse", "page": t, "prop": "text", "formatversion": 2, "format": "json"})
        body = page.get("parse", {}).get("text", "")
        body = re.sub(r"<sup[^>]*>.*?</sup>|<span[^>]*>\[सम्पादन\]</span>|\[सम्पादन\]", "", body, flags=re.S)
        for p in re.findall(r"<p[^>]*>(.*?)</p>", body, flags=re.S):
            p = " ".join(html.unescape(re.sub(r"<[^>]+>", "", p)).split())
            if p and _hindi_share(p) >= HINDI_SHARE:
                out.append(p)
    return "\n".join(out)


def story_titles(get=requests_get, limit: int = 60) -> list[str]:
    """Premchand's works linked from his author page; single stories (titles with /) first."""
    titles, params = [], {"action": "query", "prop": "links", "titles": AUTHOR, "plnamespace": 0, "pllimit": "max",
                          "format": "json"}
    while True:
        r = get(WIKISOURCE, params)
        for p in r.get("query", {}).get("pages", {}).values():
            titles += [link["title"] for link in p.get("links", [])]
        if "continue" not in r:
            break
        params = params | r["continue"]
    return sorted(titles, key=lambda t: "/" not in t)[:limit]
