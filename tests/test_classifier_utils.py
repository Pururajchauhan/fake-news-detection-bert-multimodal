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
    # Verified from chathurab1120/bert-fake-news-detector config.json id2label.
    assert DEFAULT_ID2LABEL == {0: "REAL", 1: "FAKE"}
    assert DEFAULT_MODEL_NAME == "chathurab1120/bert-fake-news-detector"


def test_label_mapping_env_override(monkeypatch):
    monkeypatch.setenv("BERT_LABEL_0", "fake")
    monkeypatch.setenv("BERT_LABEL_1", "real")
    assert get_id2label() == {0: "FAKE", 1: "REAL"}
