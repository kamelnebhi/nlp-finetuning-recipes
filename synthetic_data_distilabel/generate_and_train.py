"""Generate synthetic text-classification data with distilabel, then train a SetFit
classifier on it and evaluate on real AG News test data.

Pipeline:
  1. Build many task descriptions ("Classify the news article as World or Sports", ...)
     from the AG News label set, plus a fact- vs opinion-based variant.
  2. distilabel ``GenerateTextClassificationData`` asks an LLM to write labelled
     examples for every task, at several difficulty and clarity levels.
  3. Keep the synthetic examples whose label is one of the AG News topics and train a
     SetFit model on them; evaluate on a sample of the real AG News test split.

The LLM is OpenAI by default (needs OPENAI_API_KEY) or a Hugging Face Inference
Endpoint / serverless model (needs HF_TOKEN), selected with --llm.

Usage:
    python generate_and_train.py --llm openai --model gpt-4o-mini --num-generations 2
    python generate_and_train.py --llm hf --model meta-llama/Meta-Llama-3.1-8B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from datasets import Dataset, load_dataset

try:  # distilabel >= 1.5
    from distilabel.models import InferenceEndpointsLLM, OpenAILLM
except ImportError:  # distilabel 1.4
    from distilabel.llms import InferenceEndpointsLLM, OpenAILLM
from distilabel.pipeline import Pipeline
from distilabel.steps import LoadDataFromDicts
from distilabel.steps.tasks import GenerateTextClassificationData

TASK_TEMPLATES = [
    "Determine the news article as {}",
    "Classify news article as {}",
    "Identify the news article as {}",
    "Categorize the news article as {}",
    "Label the news article using {}",
    "Annotate the news article based on {}",
    "Determine the theme of a news article from {}",
    "Recognize the topic of the news article as {}",
]
FACT_OPINION = ["Fact-based", "Opinion-based"]
DIFFICULTIES = ["high school", "college", "PhD"]
CLARITY = ["clear", "understandable with some effort", "ambiguous"]


def build_tasks(topics: list[str], per_template: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    tasks = [{"task": t.format(" or ".join(rng.sample(topics, 2)))} for t in TASK_TEMPLATES for _ in range(per_template)]
    tasks += [{"task": t.format(" or ".join(rng.sample(FACT_OPINION, 2)))} for t in TASK_TEMPLATES]
    return tasks


def make_llm(kind: str, model: str):
    if kind == "openai":
        return OpenAILLM(model=model)  # reads OPENAI_API_KEY from the environment
    return InferenceEndpointsLLM(model_id=model)  # reads HF_TOKEN from the environment


def generate(tasks: list[dict], llm_kind: str, model: str, num_generations: int) -> list[dict]:
    with Pipeline(name="textcat-generation") as pipeline:
        loader = LoadDataFromDicts(data=tasks)
        for difficulty in DIFFICULTIES:
            for clarity in CLARITY:
                step = GenerateTextClassificationData(
                    language="English",
                    difficulty=difficulty,
                    clarity=clarity,
                    num_generations=num_generations,
                    llm=make_llm(llm_kind, model),
                    input_batch_size=8,
                )
                loader.connect(step)
    distiset = pipeline.run(use_cache=False)
    rows = []
    for name in distiset:
        for row in distiset[name]["train"]:
            if row.get("input_text") and row.get("label"):
                rows.append({"text": row["input_text"], "label": row["label"].strip()})
    return rows


def train_setfit(rows: list[dict], topics: list[str], eval_samples: int, seed: int, output_dir: str) -> None:
    from setfit import SetFitModel, Trainer, TrainingArguments

    topic_rows = [r for r in rows if r["label"] in topics]
    print(f"Synthetic examples with an AG News topic label: {len(topic_rows)} "
          f"{dict(Counter(r['label'] for r in topic_rows))}")
    train = Dataset.from_list([{"text": r["text"], "label": topics.index(r["label"])} for r in topic_rows])

    test = load_dataset("fancyzhx/ag_news", split="test").shuffle(seed=seed).select(range(eval_samples))
    model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-mpnet-base-v2", labels=topics)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(batch_size=16, num_epochs=1, seed=seed, report_to="none",
                               output_dir=os.path.join(output_dir, "setfit")),
        train_dataset=train,
        eval_dataset=test,
        metric="accuracy",
    )
    trainer.train()
    print("Accuracy on real AG News test sample:", trainer.evaluate())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", choices=["openai", "hf"], default="openai")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--tasks-per-template", type=int, default=4)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--output-dir", default="outputs/synthetic_ag_news")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    topics = load_dataset("fancyzhx/ag_news", split="train[:1]").features["label"].names
    print("AG News topics:", topics)
    tasks = build_tasks(topics, args.tasks_per_template, args.seed)
    print(f"{len(tasks)} task descriptions x {len(DIFFICULTIES) * len(CLARITY)} generation settings")

    rows = generate(tasks, args.llm, args.model, args.num_generations)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "synthetic.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} synthetic examples to {out_path}; label counts: {Counter(r['label'] for r in rows)}")

    if not args.skip_training:
        train_setfit(rows, topics, args.eval_samples, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
