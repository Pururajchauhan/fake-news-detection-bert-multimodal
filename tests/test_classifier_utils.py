"""Unit tests that run without downloading BERT."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.classifier import DEFAULT_ID2LABEL, DEFAULT_MODEL_NAME, clean_text, get_id2label


def test_clean_text_collapses_whitespace():
    assert clean_text("  Hello\n\n  world   news ") == "Hello world news"


def test_clean_text_removes_urls():
    assert clean_text("Read more at https://example.com/story today") == "Read more at today"


def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text(None) == ""


def test_default_label_mapping():
    # ahmednawaz8813/BERT_Fine_Tuned: label 0 = Fake, label 1 = Real
    # (model card, confirmed by testing on labelled examples).
    assert DEFAULT_ID2LABEL == {0: "FAKE", 1: "REAL"}
    assert DEFAULT_MODEL_NAME == "ahmednawaz8813/BERT_Fine_Tuned"


def test_label_mapping_env_override(monkeypatch):
    monkeypatch.setenv("BERT_LABEL_0", "fake")
    monkeypatch.setenv("BERT_LABEL_1", "real")
    assert get_id2label() == {0: "FAKE", 1: "REAL"}


def test_hindi_detection():
    from src.translate import detect_hindi_or_hinglish

    assert detect_hindi_or_hinglish("यह एक बड़ी खबर है जो आज सामने आई है")
    assert detect_hindi_or_hinglish("bhai ye khabar sach hai kya, sarkar ne kuch kaha hai")
    assert not detect_hindi_or_hinglish("The government announced a new policy on Tuesday.")


def test_credibility_hint():
    from src.credibility import credibility_hint

    assert "BBC" in credibility_hint(domain="www.bbc.com")
    assert "not in the built-in list" in credibility_hint(domain="random-blog.example")


def test_baseline_predict():
    import pytest

    pytest.importorskip("sklearn")
    from src.baseline import baseline_predict

    result = baseline_predict("SHOCKING secret cure doctors hide from you, share now!!!")
    assert result["label"] in ("REAL", "FAKE")
    assert 0.0 <= result["confidence"] <= 1.0


def test_report_generation():
    from src.report import make_report

    data, name, mime = make_report(
        {
            "input_type": "typed text",
            "text": "Sample news text for the report.",
            "label": "REAL",
            "confidence": 0.9,
            "probabilities": {"REAL": 0.9, "FAKE": 0.1},
            "model": "test-model",
        }
    )
    assert len(data) > 100
    assert name.endswith((".pdf", ".txt"))
