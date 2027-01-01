"""Hindi / Hinglish detection and optional translation to English.

The BERT model was trained on English news, so Hindi text is translated to
English before classification when possible. Translation uses deep-translator
(Google Translate) and needs internet. If it is unavailable, the original
text is classified as-is and the app shows a limitation note.
"""

from __future__ import annotations

import re

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
HINGLISH_WORDS = {
    "hai", "hain", "kya", "nahi", "nhi", "aur", "mein", "mera", "meri",
    "karke", "karna", "hoga", "hogi", "bhai", "yaar", "bahut", "accha",
    "sarkar", "khabar", "logon", "gaya", "gayi", "raha", "rahi", "kuch",
}


def detect_hindi_or_hinglish(text: str) -> bool:
    if DEVANAGARI.search(text or ""):
        return True
    words = re.findall(r"[a-zA-Z]+", (text or "").lower())
    if len(words) < 5:
        return False
    hits = sum(1 for word in words if word in HINGLISH_WORDS)
    return hits >= 3 and hits / len(words) > 0.08


def translate_to_english(text: str) -> tuple[str, bool, str]:
    """Return (text_to_classify, translated_flag, note)."""
    if not detect_hindi_or_hinglish(text):
        return text, False, ""
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        return text, False, (
            "Hindi/Hinglish text detected, but deep-translator is not installed, "
            "so the original text was classified. BERT was trained on English "
            "news, so the result may be less reliable."
        )
    try:
        translated = GoogleTranslator(source="auto", target="en").translate(text[:4500])
        if translated and translated.strip():
            return translated.strip(), True, (
                "Hindi/Hinglish text detected and translated to English before "
                "classification, because the BERT model was trained on English news."
            )
    except Exception:
        pass
    return text, False, (
        "Hindi/Hinglish text detected, but translation failed (internet is "
        "required). The original text was classified, so the result may be "
        "less reliable."
    )
