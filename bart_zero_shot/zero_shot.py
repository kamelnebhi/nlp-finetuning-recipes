"""Zero-shot text classification with an NLI model (BART-large-MNLI).

Each candidate label is turned into a hypothesis ("This example is {label}.") and the
model scores entailment between the text (premise) and every hypothesis. Two modes:

  * single-label: softmax over the entailment logits of all labels;
  * per-label binary: P(entailment) vs P(contradiction) for each label independently.

Evaluated here on TweetEval sentiment without any training, a useful baseline to
compare with the fine-tuned RoBERTa in ``../tweet_sentiment_roberta``.

Usage:
    python zero_shot.py --text "I really love my life"
    python zero_shot.py --evaluate --max-samples 500
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "facebook/bart-large-mnli"


class NLIZeroShotClassifier:
    def __init__(self, model_id: str = MODEL_ID, template: str = "This example is {}.", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        self.template = template
        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.entail_id, self.contra_id = label2id["entailment"], label2id["contradiction"]

    @torch.no_grad()
    def entailment_logits(self, text: str, labels: list[str]) -> torch.Tensor:
        enc = self.tokenizer([text] * len(labels), [self.template.format(l) for l in labels],
                             return_tensors="pt", padding=True, truncation="only_first").to(self.device)
        return self.model(**enc).logits  # [n_labels, 3]

    def predict_proba(self, text: str, labels: list[str]) -> np.ndarray:
        """Single-label: distribution over candidate labels."""
        logits = self.entailment_logits(text, labels)[:, self.entail_id]
        return logits.softmax(dim=0).cpu().numpy()

    def label_probability(self, text: str, label: str) -> float:
        """Per-label binary probability that ``label`` applies to ``text``."""
        logits = self.entailment_logits(text, [label])[:, [self.contra_id, self.entail_id]]
        return float(logits.softmax(dim=-1)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", default=None)
    parser.add_argument("--labels", nargs="+", default=["negative", "neutral", "positive"])
    parser.add_argument("--evaluate", action="store_true", help="Evaluate on the TweetEval sentiment test split.")
    parser.add_argument("--max-samples", type=int, default=500)
    args = parser.parse_args()

    clf = NLIZeroShotClassifier()
    if args.text:
        probs = clf.predict_proba(args.text, args.labels)
        for label, p in sorted(zip(args.labels, probs), key=lambda x: -x[1]):
            print(f"{label:<12} {p:.3f}")
        print(f"P('positive' applies) = {clf.label_probability(args.text, 'positive'):.3f}")

    if args.evaluate:
        test = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
        test = test.shuffle(seed=42).select(range(min(args.max_samples, len(test))))
        names = test.features["label"].names  # ["negative", "neutral", "positive"]
        preds = [int(np.argmax(clf.predict_proba(t, names))) for t in tqdm(test["text"], desc="Zero-shot")]
        refs = test["label"]
        print(classification_report(refs, preds, target_names=names, digits=4, zero_division=0))
        print({"accuracy": accuracy_score(refs, preds), "macro_f1": f1_score(refs, preds, average="macro")})


if __name__ == "__main__":
    main()
