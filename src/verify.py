"""Source verification / cross-check.

Searches the web for coverage matching the checked news text and returns
the top results with their source domains. This is a cross-check hint,
not proof: matching coverage on known outlets is a good sign, and no
matching coverage is a reason for caution, but neither settles the truth.

Multiple independent search backends are tried in order, because some
search services block or rate-limit cloud-hosting IP addresses (for
example Streamlit Community Cloud), which made a DuckDuckGo-only search
return nothing there even for genuine news:

1. Google News RSS  (no API key, works well from cloud IPs)
2. Bing News RSS    (no API key)
3. DuckDuckGo via the ``ddgs`` package
4. DuckDuckGo HTML endpoint

The result distinguishes "the search could not run" (every backend
failed) from "the search ran but found no matching coverage", so a
blocked search is never presented as evidence that news is fake.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

from src.credibility import KNOWN_OUTLETS

# Extra well-known domains counted as known news sources for cross-checks.
EXTRA_KNOWN = {
    "isro.gov.in": "ISRO (Government of India)",
    "nasa.gov": "NASA",
    "bbc.com": "BBC",
    "theguardian.com": "The Guardian",
    "nytimes.com": "The New York Times",
    "washingtonpost.com": "The Washington Post",
    "aljazeera.com": "Al Jazeera",
    "cnn.com": "CNN",
    "espncricinfo.com": "ESPNcricinfo",
    "pib.gov.in": "Press Information Bureau (Government of India)",
}

ALL_KNOWN = {**KNOWN_OUTLETS, **EXTRA_KNOWN}

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "will", "has", "have", "had", "this",
    "that", "it", "its", "as", "at", "by", "from", "be", "been", "after",
    "before", "over", "under", "about", "into", "than", "then", "so",
    "breaking", "confirmed", "confirm", "confirms", "says", "said",
    "report", "reports", "reported", "news", "share", "everyone",
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "en-IN,en;q=0.9"}
TIMEOUT = 12


@dataclass
class SourceMatch:
    title: str
    url: str
    domain: str
    snippet: str
    known_source: str = ""  # name if domain is a known outlet, else ""


def _first_sentence_words(text: str) -> list[str]:
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text or "")
    first = re.split(r"[.!?\n]", cleaned.strip())[0]
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", first)


def build_query(text: str, max_words: int = 12) -> str:
    """Build a search query from the most distinctive words of the text."""
    picked: list[str] = []
    for word in _first_sentence_words(text):
        if word.lower() in STOPWORDS:
            continue
        picked.append(word)
        if len(picked) >= max_words:
            break
    return " ".join(picked)


def build_short_query(text: str, max_words: int = 6) -> str:
    """Shorter keyword query: entities, numbers and long words first."""
    words = _first_sentence_words(text)
    scored = []
    for i, word in enumerate(words):
        if word.lower() in STOPWORDS:
            continue
        score = 0
        if i > 0 and word[:1].isupper():  # named entity, not sentence start
            score += 3
        if any(ch.isdigit() for ch in word) or "-" in word:
            score += 3
        if word.isupper() and len(word) >= 2:  # acronym like ISRO
            score += 3
        if len(word) >= 7:
            score += 1
        scored.append((-score, i, word))
    scored.sort()
    chosen = sorted(scored[:max_words], key=lambda item: item[1])
    return " ".join(word for _, _, word in chosen)


def _distinctive_keywords(text: str) -> set[str]:
    keywords = set()
    for i, word in enumerate(_first_sentence_words(text)):
        lowered = word.lower()
        if lowered in STOPWORDS or len(lowered) < 4:
            continue
        if (
            len(lowered) >= 6
            or any(ch.isdigit() for ch in word)
            or "-" in word
            or (word.isupper() and len(word) >= 2)
            or (i > 0 and word[:1].isupper())
        ):
            keywords.add(lowered)
    return keywords


def _is_relevant(match: SourceMatch, keywords: set[str]) -> bool:
    """Keep only results that actually talk about the same claim.

    News search can return loosely related stories (for example any
    story mentioning the Moon). A result counts as matching coverage
    only if its title/snippet shares at least two distinctive keywords
    with the checked text, including one rare keyword (a name, acronym,
    hyphenated/numbered term, or long word).
    """
    if not keywords:
        return True
    haystack = f"{match.title} {match.snippet}".lower()
    hits = {kw for kw in keywords if kw in haystack}
    if len(hits) < 2:
        return False
    rare = {
        kw for kw in keywords
        if len(kw) >= 8 or "-" in kw or any(ch.isdigit() for ch in kw)
    }
    return not rare or bool(hits & rare)


def _domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def known_source_name(domain: str) -> str:
    domain = (domain or "").lower()
    for known_domain, name in ALL_KNOWN.items():
        if domain == known_domain or domain.endswith("." + known_domain):
            return name
    return ""


def _known_from_source_name(name: str) -> str:
    lowered = (name or "").strip().lower()
    for known_name in ALL_KNOWN.values():
        if lowered and lowered in known_name.lower():
            return known_name
    return ""


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "").replace("&nbsp;", " ").strip()


def _parse_rss(xml_text: str, max_results: int) -> list[SourceMatch]:
    root = ET.fromstring(xml_text)
    matches = []
    for item in root.iter("item"):
        title = _strip_html(item.findtext("title") or "")
        url = (item.findtext("link") or "").strip()
        if not title or not url:
            continue
        # Google News items carry <source url="https://publisher/...">Name</source>
        source_el = item.find("source")
        source_name = ""
        domain = _domain_of(url)
        if source_el is not None:
            source_name = (source_el.text or "").strip()
            source_url = source_el.get("url") or ""
            if source_url:
                domain = _domain_of(source_url)
        snippet = _strip_html(item.findtext("description") or "")
        pub_date = (item.findtext("pubDate") or "").strip()
        if pub_date:
            snippet = f"{pub_date}. {snippet}".strip()
        known = known_source_name(domain) or _known_from_source_name(source_name)
        matches.append(
            SourceMatch(
                title=title,
                url=url,
                domain=domain,
                snippet=snippet[:300],
                known_source=known,
            )
        )
        if len(matches) >= max_results:
            break
    return matches


def _search_google_news(query: str, max_results: int) -> list[SourceMatch]:
    import requests

    url = (
        "https://news.google.com/rss/search?q="
        + quote_plus(query)
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return _parse_rss(response.text, max_results)


def _search_bing_news(query: str, max_results: int) -> list[SourceMatch]:
    import requests

    url = "https://www.bing.com/news/search?q=" + quote_plus(query) + "&format=rss"
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return _parse_rss(response.text, max_results)


def _search_ddgs(query: str, max_results: int) -> list[SourceMatch]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # older package name
    matches = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            url = item.get("href") or item.get("url") or ""
            if not url:
                continue
            domain = _domain_of(url)
            matches.append(
                SourceMatch(
                    title=(item.get("title") or url).strip(),
                    url=url,
                    domain=domain,
                    snippet=(item.get("body") or "").strip(),
                    known_source=known_source_name(domain),
                )
            )
    return matches


def _search_ddg_html(query: str, max_results: int) -> list[SourceMatch]:
    import requests
    from bs4 import BeautifulSoup

    response = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    matches = []
    for block in soup.select(".result")[:max_results]:
        link = block.select_one(".result__a")
        if not link or not link.get("href"):
            continue
        url = link["href"]
        # DuckDuckGo wraps links as //duckduckgo.com/l/?uddg=<encoded url>
        parsed = urlparse(url)
        if "duckduckgo.com" in parsed.netloc:
            target = parse_qs(parsed.query).get("uddg", [""])[0]
            url = unquote(target) if target else url
        snippet_el = block.select_one(".result__snippet")
        domain = _domain_of(url)
        matches.append(
            SourceMatch(
                title=link.get_text(" ", strip=True),
                url=url,
                domain=domain,
                snippet=snippet_el.get_text(" ", strip=True) if snippet_el else "",
                known_source=known_source_name(domain),
            )
        )
    return matches


BACKENDS = (
    ("Google News", _search_google_news),
    ("Bing News", _search_bing_news),
    ("DuckDuckGo", _search_ddgs),
    ("DuckDuckGo HTML", _search_ddg_html),
)


def verify_sources(text: str, max_results: int = 6) -> dict:
    """Cross-check the text against web coverage.

    Returns {"query", "matches", "known_count", "summary", "error",
    "status"} where status is one of "found", "no_coverage",
    "search_failed" or "too_short". Never raises: search failures are
    reported so classification is never broken by verification.
    """
    query = build_query(text)
    result = {
        "query": query,
        "matches": [],
        "known_count": 0,
        "summary": "",
        "error": "",
        "status": "search_failed",
    }
    if len(query) < 8:
        result["status"] = "too_short"
        result["summary"] = "Text is too short for a source cross-check."
        return result

    keywords = _distinctive_keywords(text)
    queries = [query]
    short = build_short_query(text)
    if short and short.lower() != query.lower():
        queries.append(short)

    errors: list[str] = []
    search_ran = False  # at least one backend answered, even with no hits
    matches: list[SourceMatch] = []
    for current_query in queries:
        for backend_name, search in BACKENDS:
            try:
                found = search(current_query, max_results * 2)
                search_ran = True
            except Exception as exc:  # blocked, no internet, package missing
                errors.append(f"{backend_name}: {str(exc)[:120]}")
                continue
            relevant = [m for m in found if _is_relevant(m, keywords)]
            if relevant:
                matches = relevant
                result["query"] = current_query
                break
        if matches:
            break

    if not matches:
        result["error"] = "; ".join(errors)
        if search_ran:
            result["status"] = "no_coverage"
            result["summary"] = (
                "No matching coverage found on known news sources - treat "
                "with caution and verify before sharing."
            )
        else:
            result["status"] = "search_failed"
            result["summary"] = (
                "Source verification search could not run right now (the "
                "search services could not be reached). This does not mean "
                "the news is fake - please check a trusted news website "
                "yourself before sharing."
            )
        return result

    # Dedupe by title, known outlets first, keep original order per group.
    seen: set[str] = set()
    unique = []
    for match in matches:
        key = match.title.lower()
        if key not in seen:
            seen.add(key)
            unique.append(match)
    unique.sort(key=lambda m: 0 if m.known_source else 1)
    unique = unique[:max_results]
    known = [m for m in unique if m.known_source]
    result["matches"] = unique
    result["known_count"] = len(known)
    result["status"] = "found" if known else "no_coverage"
    if known:
        names = ", ".join(sorted({m.known_source for m in known}))
        result["summary"] = (
            f"Found matching coverage on {len(known)} known news source(s): "
            f"{names}. That is a good sign, but still read the original "
            "report before sharing."
        )
    else:
        result["summary"] = (
            "No matching coverage found on known news sources - treat with "
            "caution and verify before sharing."
        )
    return result
