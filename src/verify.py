"""Source verification / cross-check.

Searches the web for coverage matching the checked news text and returns
the top results with their source domains. This is a cross-check hint,
not proof: matching coverage on known outlets is a good sign, and no
matching coverage is a reason for caution, but neither settles the truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse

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
}


@dataclass
class SourceMatch:
    title: str
    url: str
    domain: str
    snippet: str
    known_source: str = ""  # name if domain is a known outlet, else ""


def build_query(text: str, max_words: int = 12) -> str:
    """Build a search query from the most distinctive words of the text."""
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text or "")
    # Prefer the first sentence (usually the headline / main claim).
    first = re.split(r"[.!?\n]", cleaned.strip())[0]
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", first)
    picked: list[str] = []
    for word in words:
        if word.lower() in STOPWORDS and len(picked) >= 4:
            continue
        picked.append(word)
        if len(picked) >= max_words:
            break
    return " ".join(picked)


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
        headers={"User-Agent": "Mozilla/5.0 (compatible; FakeNewsChecker/1.0)"},
        timeout=15,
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


def verify_sources(text: str, max_results: int = 6) -> dict:
    """Cross-check the text against web coverage.

    Returns {"query": str, "matches": [SourceMatch], "known_count": int,
    "summary": str, "error": str}. Never raises: search failures are
    reported in "error" so classification is never broken by verification.
    """
    query = build_query(text)
    result = {"query": query, "matches": [], "known_count": 0, "summary": "", "error": ""}
    if len(query) < 8:
        result["summary"] = "Text is too short for a source cross-check."
        return result
    matches: list[SourceMatch] = []
    errors = []
    for search in (_search_ddgs, _search_ddg_html):
        try:
            matches = search(query, max_results)
            if matches:
                break
        except Exception as exc:  # no internet, blocked, package missing...
            errors.append(str(exc)[:160])
    if not matches:
        result["error"] = "; ".join(errors)
        result["summary"] = (
            "No matching coverage found on known news sources - treat with "
            "caution and verify before sharing."
        )
        return result
    # Known outlets first, keep original order inside each group.
    matches.sort(key=lambda m: 0 if m.known_source else 1)
    known = [m for m in matches if m.known_source]
    result["matches"] = matches
    result["known_count"] = len(known)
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
