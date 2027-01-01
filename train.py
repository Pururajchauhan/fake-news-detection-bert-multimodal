"""Fine-tune bert-base-uncased on your own fake news dataset.

Dataset format (CSV with header):
    text,label
    "Some real news article...",0
    "Some fake news article...",1
Label mapping: 0 = REAL, 1 = FAKE (same as the default model).

Usage:
    python train.py --data data/sample_data.csv --output models/my-bert-fake-news
    BERT_MODEL_NAME=models/my-bert-fake-news streamlit run app.py

Note: the bundled sample_data.csv is only a tiny format example.
Use a real dataset (for example WELFake or ISOT) for a useful model.
"""

import argparse

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "bert-base-uncased"
ID2LABEL = {0: "Real", 1: "Fake"}
LABEL2ID = {"Real": 0, "Fake": 1}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted"),
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT for fake news detection")
    parser.add_argument("--data", default="data/sample_data.csv", help="CSV with text,label columns")
    parser.add_argument("--output", default="models/my-bert-fake-news", help="Output directory")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    frame = pd.read_csv(args.data).dropna(subset=["text", "label"])
    frame["label"] = frame["label"].astype(int)
    train_frame, eval_frame = train_test_split(
        frame, test_size=0.15, random_state=42, stratify=frame["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def tokenize(batch):
        return tokenizer(
            batch["text"], truncation=True, max_length=args.max_length, padding="max_length"
        )

    train_dataset = Dataset.from_pandas(train_frame).map(tokenize, batched=True)
    eval_dataset = Dataset.from_pandas(eval_frame).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=50,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved fine-tuned model to {args.output}")
    print(f"Run the app with: BERT_MODEL_NAME={args.output} streamlit run app.py")


if __name__ == "__main__":
    main()
