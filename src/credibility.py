"""Simple source credibility hint.

This is only a small built-in list of well-known outlets. It is a hint for
the user, never a verdict: a known outlet can still publish a wrong story
and an unknown source can still be correct.
"""

from __future__ import annotations

KNOWN_OUTLETS = {
    "bbc.com": "BBC",
    "bbc.co.uk": "BBC",
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "thehindu.com": "The Hindu",
    "indianexpress.com": "The Indian Express",
    "timesofindia.indiatimes.com": "Times of India",
    "hindustantimes.com": "Hindustan Times",
    "ndtv.com": "NDTV",
    "pib.gov.in": "Press Information Bureau (Government of India)",
    "gov.in": "Government of India website",
    "who.int": "World Health Organization",
    "un.org": "United Nations",
}


def credibility_hint(domain: str = "", text: str = "") -> str:
    domain = (domain or "").lower().replace("www.", "")
    for known_domain, name in KNOWN_OUTLETS.items():
        if domain == known_domain or domain.endswith("." + known_domain):
            return (
                f"Source hint: this is from {name}, a well-known outlet. "
                "That is a good sign, but still verify important claims."
            )
    lowered = (text or "").lower()
    for name in set(KNOWN_OUTLETS.values()):
        if name.lower() in lowered:
            return (
                f"Source hint: the text mentions {name}, a well-known outlet. "
                "Mentioning a name does not prove the story came from there, "
                "so verify on the outlet's own website."
            )
    if domain:
        return (
            f"Source hint: '{domain}' is not in the built-in list of well-known "
            "outlets. That does not mean the news is fake, but check the claim "
            "on a trusted source before sharing."
        )
    return ""
