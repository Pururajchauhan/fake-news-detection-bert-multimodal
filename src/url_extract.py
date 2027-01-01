"""Fetch a news article URL and extract its main text."""

from __future__ import annotations

import re


class URLFetchError(RuntimeError):
    pass


def extract_article(url: str, timeout: int = 15) -> dict:
    """Return {"title": str, "text": str, "domain": str} for a news URL."""
    if not re.match(r"^https?://", url or ""):
        raise URLFetchError("Please enter a full URL starting with http:// or https://")
    try:
        import requests
    except ImportError as exc:
        raise URLFetchError("requests is not installed. Run: pip install -r requirements.txt") from exc
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise URLFetchError(
            "beautifulsoup4 is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        response = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (FakeNewsDetection student project)"},
        )
        response.raise_for_status()
    except Exception as exc:
        raise URLFetchError(
            f"Could not fetch this URL. The site may block automated access or the "
            f"link may be wrong. Original error: {exc}"
        ) from exc

    soup = BeautifulSoup(response.text, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    heading = soup.find("h1")
    if heading and heading.get_text(strip=True):
        title = heading.get_text(strip=True)

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    paragraphs = []
    for paragraph in soup.find_all("p"):
        text = paragraph.get_text(" ", strip=True)
        if len(text) >= 40:
            paragraphs.append(text)
    article_text = "\n\n".join(paragraphs)
    if len(article_text) < 100:
        article_text = soup.get_text(" ", strip=True)
    article_text = re.sub(r"\s+", " ", article_text).strip()
    if len(article_text) < 50:
        raise URLFetchError(
            "Could not extract enough article text from this page. "
            "Try copying the news text into the Text tab instead."
        )

    domain_match = re.match(r"^https?://([^/]+)", url)
    domain = domain_match.group(1).lower().replace("www.", "") if domain_match else ""
    return {"title": title, "text": article_text[:8000], "domain": domain}
