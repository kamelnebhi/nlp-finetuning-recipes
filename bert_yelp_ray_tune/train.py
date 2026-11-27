"""Fine-tune BERT on Yelp review ratings, with Ray Train for distributed training and
Ray Tune for hyper-parameter search.

Modes:
  --mode single : plain Hugging Face Trainer (one process), useful as a baseline.
  --mode tune   : Ray Tune samples learning rate / weight decay / epochs, each trial runs a
                  Ray Train TorchTrainer, the best trial is chosen by eval loss.

Usage:
    python train.py --mode single --train-samples 2000 --eval-samples 1000
    python train.py --mode tune --num-samples 8 --train-samples 5000 --eval-samples 1000
"""

from __future__ import annotations

import argparse
import os

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

DATASET_ID = "Yelp/yelp_review_full"  # 5 classes: 1-5 stars
NUM_LABELS = 5


def load_subsets(train_samples: int, eval_samples: int, seed: int):
    raw = load_dataset(DATASET_ID)
    train = raw["train"].shuffle(seed=seed).select(range(train_samples))
    evaluation = raw["test"].shuffle(seed=seed).select(range(eval_samples))
    return train, evaluation


def accuracy_fn():
    metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return metric.compute(predictions=np.argmax(logits, axis=-1), references=labels)

    return compute_metrics


def run_single(args) -> None:
    train, evaluation = load_subsets(args.train_samples, args.eval_samples, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=args.max_length)

    train, evaluation = train.map(tokenize, batched=True), evaluation.map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id, num_labels=NUM_LABELS)
    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "single"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=3,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=evaluation,
                      compute_metrics=accuracy_fn())
    trainer.train()
    print(trainer.evaluate())


def run_tune(args) -> None:
    import ray
    import ray.train
    from ray import tune
    from ray.train import CheckpointConfig, RunConfig, ScalingConfig
    from ray.train.huggingface.transformers import RayTrainReportCallback, prepare_trainer
    from ray.train.torch import TorchTrainer

    # RAY_TMPDIR (env) controls where Ray writes its session files.
    ray.init(ignore_reinit_error=True)
    train, evaluation = load_subsets(args.train_samples, args.eval_samples, args.seed)
    ray_datasets = {"train": ray.data.from_huggingface(train), "eval": ray.data.from_huggingface(evaluation)}
    use_gpu = torch.cuda.is_available()
    steps_per_epoch = args.train_samples // (args.batch_size * args.num_workers)

    def train_func(config):
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        device = ray.train.torch.get_device()

        def collate_fn(batch):
            outputs = tokenizer(list(batch["text"]), truncation=True, padding="longest",
                                max_length=args.max_length, return_tensors="pt")
            outputs["labels"] = torch.as_tensor(batch["label"], dtype=torch.long)
            return {k: v.to(device) for k, v in outputs.items()}

        model = AutoModelForSequenceClassification.from_pretrained(args.model_id, num_labels=NUM_LABELS)
        train_iter = ray.train.get_dataset_shard("train").iter_torch_batches(
            batch_size=args.batch_size, collate_fn=collate_fn)
        eval_iter = ray.train.get_dataset_shard("eval").iter_torch_batches(
            batch_size=args.batch_size, collate_fn=collate_fn)
        epochs = config["epochs"]
        training_args = TrainingArguments(
            output_dir="hf_output",
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=config["learning_rate"],
            weight_decay=config["weight_decay"],
            num_train_epochs=epochs,
            max_steps=steps_per_epoch * epochs,  # iterable datasets have no length
            fp16=use_gpu,
            disable_tqdm=True,
            report_to="none",
        )
        trainer = Trainer(model=model, args=training_args, train_dataset=train_iter, eval_dataset=eval_iter,
                          compute_metrics=accuracy_fn())
        trainer.add_callback(RayTrainReportCallback())
        trainer = prepare_trainer(trainer)
        trainer.train()

    trainer = TorchTrainer(
        train_func,
        scaling_config=ScalingConfig(num_workers=args.num_workers, use_gpu=use_gpu),
        datasets=ray_datasets,
        run_config=RunConfig(
            storage_path=os.path.abspath(os.path.join(args.output_dir, "ray")),
            checkpoint_config=CheckpointConfig(num_to_keep=1, checkpoint_score_attribute="eval_loss",
                                               checkpoint_score_order="min"),
        ),
    )
    tuner = tune.Tuner(
        trainer,
        param_space={"train_loop_config": {
            "learning_rate": tune.loguniform(1e-5, 1e-4),
            "weight_decay": tune.choice([0.0, 0.01, 0.1]),
            "epochs": tune.choice([2, 3]),
        }},
        tune_config=tune.TuneConfig(metric="eval_loss", mode="min", num_samples=args.num_samples),
    )
    results = tuner.fit()
    best = results.get_best_result()
    print("Best config:", best.config["train_loop_config"])
    print("Best metrics:", {k: v for k, v in best.metrics.items() if k.startswith("eval_")})
    results.get_dataframe().to_csv(os.path.join(args.output_dir, "tune_results.csv"), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["single", "tune"], default="single")
    parser.add_argument("--model-id", default="bert-base-uncased")
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=1, help="Ray Train workers (one per GPU).")
    parser.add_argument("--num-samples", type=int, default=4, help="Ray Tune trials.")
    parser.add_argument("--output-dir", default="outputs/bert_yelp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    run_single(args) if args.mode == "single" else run_tune(args)


if __name__ == "__main__":
    main()
