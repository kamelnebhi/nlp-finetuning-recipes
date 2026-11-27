"""Predict the CEFR level (A1-C2) of individual English words.

Data: ``Alex123321/english_cefr_dataset`` (word, CEFR level, part of speech).
Each word is tokenised on its own; every sub-word token receives the word's label and
the model is trained with ``BertForTokenClassification``. At inference the word-level
prediction is the majority vote over its sub-word tokens. This keeps the token
classification head, so the model can later be applied to every word of a sentence,
for example to highlight advanced vocabulary.

Usage:
    python train.py
    python train.py --model-id bert-base-cased --epochs 5 --predict "The ubiquitous smartphone changed everything"
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

CEFR = ["A1", "A2", "B1", "B2", "C1", "C2"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default="bert-base-cased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--output-dir", default="model_saved/bert-cefr-words")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predict", default=None, help="Optional sentence to tag after training.")
    args = parser.parse_args()

    raw = load_dataset("Alex123321/english_cefr_dataset")["train"]
    raw = raw.filter(lambda ex: ex["ud_word"] is not None and ex["ud_word_level"] in CEFR)
    label2id = {lvl: i for i, lvl in enumerate(CEFR)}

    first = raw.train_test_split(test_size=0.2, seed=args.seed)
    second = first["test"].train_test_split(test_size=0.5, seed=args.seed)
    splits = DatasetDict({"train": first["train"], "validation": second["train"], "test": second["test"]})
    print(splits)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    def preprocess(example):
        enc = tokenizer(example["ud_word"], truncation=True, max_length=16)
        label = label2id[example["ud_word_level"]]
        # Special tokens ([CLS], [SEP]) are ignored by the loss (-100).
        enc["labels"] = [-100 if wid is None else label for wid in enc.word_ids()]
        return enc

    tokenized = splits.map(preprocess, remove_columns=splits["train"].column_names)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_id, num_labels=len(CEFR), id2label=dict(enumerate(CEFR)), label2id=label2id)

    def word_predictions(logits, labels):
        """Majority vote over the sub-word tokens of each word."""
        preds, refs = [], []
        for row_logits, row_labels in zip(logits, labels):
            mask = row_labels != -100
            votes = np.argmax(row_logits[mask], axis=-1)
            preds.append(np.bincount(votes, minlength=len(CEFR)).argmax())
            refs.append(row_labels[mask][0])
        return np.array(refs), np.array(preds)

    def compute_metrics(eval_pred):
        refs, preds = word_predictions(*eval_pred)
        return {"accuracy": accuracy_score(refs, preds),
                "qwk": cohen_kappa_score(refs, preds, weights="quadratic")}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="qwk",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized["train"],
                      eval_dataset=tokenized["validation"], tokenizer=tokenizer,
                      data_collator=DataCollatorForTokenClassification(tokenizer), compute_metrics=compute_metrics)
    trainer.train()

    prediction = trainer.predict(tokenized["test"])
    refs, preds = word_predictions(prediction.predictions, prediction.label_ids)
    print(classification_report(refs, preds, labels=list(range(len(CEFR))), target_names=CEFR, zero_division=0))
    print({k: v for k, v in prediction.metrics.items() if k.startswith("test_")})

    if args.predict:
        words = args.predict.split()
        enc = tokenizer(words, is_split_into_words=True, return_tensors="pt").to(trainer.model.device)
        with torch.no_grad():
            token_preds = trainer.model(**enc).logits.argmax(-1)[0].tolist()
        word_ids = enc.word_ids()
        for i, word in enumerate(words):
            votes = [token_preds[t] for t, w in enumerate(word_ids) if w == i]
            print(f"{word:<20} {CEFR[max(set(votes), key=votes.count)]}")


if __name__ == "__main__":
    main()
