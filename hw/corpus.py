"""Download plain text from random Wikipedia articles, to count letters, pairs and triplets."""
import json
import urllib.parse
import urllib.request

from hw.units import Script

WIKI = {"roman": "en", "devanagari": "hi", "kannada": "kn"}
PER_REQUEST = 20


def requests_get(url: str, params: dict) -> dict:
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers={"User-Agent": "hw-corpus/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch_corpus(script: Script, n_articles: int, get=requests_get) -> str:
    url = f"https://{WIKI[script]}.wikipedia.org/w/api.php"
    texts: list[str] = []
    for _ in range(n_articles * 2):  # TextExtracts may return fewer full extracts than pages
        if len(texts) >= n_articles:
            break
        params = {"action": "query", "generator": "random", "grnnamespace": 0, "grnlimit": PER_REQUEST,
                  "prop": "extracts", "explaintext": 1, "exlimit": "max", "format": "json"}
        pages = get(url, params).get("query", {}).get("pages", {})
        if not pages:
            break
        texts += [p["extract"] for p in pages.values() if p.get("extract")]
    return "\n".join(texts[:n_articles])
