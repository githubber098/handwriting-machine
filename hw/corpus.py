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
