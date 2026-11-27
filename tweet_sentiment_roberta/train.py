"""Tweet sentiment classification (negative / neutral / positive) with RoBERTa.

Data: the ``sentiment`` subset of TweetEval (SemEval-2017 Task 4), which ships with
train / validation / test splits. Optional light filtering removes very short tweets
and tweets that are only a URL.

Usage:
    python train.py
    python train.py --model-id FacebookAI/roberta-base --epochs 3 --min-tokens 3
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

URL_PATTERN = re.compile(r"https?://\S+")


def keep_tweet(text: str, min_tokens: int, drop_urls: bool) -> bool:
    if drop_urls and URL_PATTERN.search(text):
        return False
    return len(text.split()) >= min_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default="FacebookAI/roberta-base")
    parser.add_argument("--min-tokens", type=int, default=3)
    parser.add_argument("--drop-urls", action="store_true", help="Drop tweets containing a URL (train only).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Subsample training data (quick runs).")
    parser.add_argument("--output-dir", default="model_saved/roberta-tweet-sentiment")
    args = parser.parse_args()

    dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
    label_names = dataset["train"].features["label"].names
    # Filter the training data only; evaluation splits stay untouched for comparability.
    dataset["train"] = dataset["train"].filter(lambda ex: keep_tweet(ex["text"], args.min_tokens, args.drop_urls))
    if args.max_train_samples:
        n = min(args.max_train_samples, len(dataset["train"]))
        dataset["train"] = dataset["train"].shuffle(seed=42).select(range(n))
    print(dataset)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenized = dataset.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length),
                            batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id, num_labels=len(label_names),
        id2label=dict(enumerate(label_names)), label2id={n: i for i, n in enumerate(label_names)},
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds), "macro_f1": f1_score(labels, preds, average="macro")}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.06,
        fp16=torch.cuda.is_available(),
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized["train"],
                      eval_dataset=tokenized["validation"], tokenizer=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics)
    trainer.train()

    prediction = trainer.predict(tokenized["test"])
    preds = np.argmax(prediction.predictions, axis=-1)
    print(classification_report(prediction.label_ids, preds, target_names=label_names, digits=4))
    print(prediction.metrics)
    trainer.save_model(os.path.join(args.output_dir, "best"))


if __name__ == "__main__":
    main()
