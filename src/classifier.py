"""BERT-based fake news classifier.

Default model: ahmednawaz8813/BERT_Fine_Tuned
(a fine-tuned bert-base-uncased model trained on a balanced real/fake
news dataset). Label mapping from the model card, confirmed by testing
the model on labelled real and fake examples:
    0 -> Fake
    1 -> Real
Model credit: https://huggingface.co/ahmednawaz8813/BERT_Fine_Tuned

Note: an earlier default (chathurab1120/bert-fake-news-detector, trained
on WELFake) was replaced because it marked genuine Indian news such as
the ISRO Chandrayaan-3 landing as FAKE with 99% confidence - a known
shortcut-learning problem with WELFake-style training data.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

DEFAULT_MODEL_NAME = "ahmednawaz8813/BERT_Fine_Tuned"

# Label mapping of the default model (see docstring above).
# If you switch models with BERT_MODEL_NAME, also set BERT_LABEL_0 / BERT_LABEL_1
# to match that model's own label mapping.
DEFAULT_ID2LABEL = {0: "FAKE", 1: "REAL"}


def clean_text(text: str) -> str:
    """Light text cleaning: collapse whitespace and strip URLs."""
    if not text:
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_id2label() -> dict[int, str]:
    label0 = os.environ.get("BERT_LABEL_0", DEFAULT_ID2LABEL[0]).upper()
    label1 = os.environ.get("BERT_LABEL_1", DEFAULT_ID2LABEL[1]).upper()
    return {0: label0, 1: label1}


@dataclass
class Prediction:
    label: str            # "REAL" or "FAKE"
    confidence: float     # 0.0 - 1.0, probability of the predicted label
    probabilities: dict   # {"REAL": p, "FAKE": p}
    model_name: str


class BertFakeNewsClassifier:
    """Lazy-loading BERT sequence classifier for REAL vs FAKE news."""

    def __init__(self, model_name: str | None = None, max_length: int = 512):
        self.model_name = model_name or os.environ.get(
            "BERT_MODEL_NAME", DEFAULT_MODEL_NAME
        )
        self.max_length = max_length
        self.id2label = get_id2label()
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependencies. Install them with: pip install -r requirements.txt"
            ) from exc
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not download/load the BERT model '{self.model_name}'. "
                "Check your internet connection and the BERT_MODEL_NAME value. "
                f"Original error: {exc}"
            ) from exc
        self._model.eval()
        self._torch = torch

    def predict(self, text: str) -> Prediction:
        cleaned = clean_text(text)
        if len(cleaned) < 10:
            raise ValueError(
                "Text is too short to classify. Please provide a headline or article."
            )
        self._load()
        torch = self._torch
        inputs = self._tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0].tolist()
        probabilities = {
            self.id2label.get(i, f"LABEL_{i}"): float(p) for i, p in enumerate(probs)
        }
        best_id = max(range(len(probs)), key=lambda i: probs[i])
        return Prediction(
            label=self.id2label.get(best_id, f"LABEL_{best_id}"),
            confidence=float(probs[best_id]),
            probabilities=probabilities,
            model_name=self.model_name,
        )


_classifier: BertFakeNewsClassifier | None = None


def get_classifier() -> BertFakeNewsClassifier:
    """Return a cached classifier instance."""
    global _classifier
    if _classifier is None:
        _classifier = BertFakeNewsClassifier()
    return _classifier


def classify_text(text: str) -> Prediction:
    return get_classifier().predict(text)
