# nlp-finetuning-recipes

Small, self-contained recipes for common NLP fine-tuning patterns with Hugging Face Transformers. Each folder has its own `README.md`, `requirements.txt` and a single runnable script, and uses only public datasets.

| Recipe | Technique | Data | Entry point |
|---|---|---|---|
| [`bert_yelp_ray_tune/`](bert_yelp_ray_tune) | Sequence classification, **Ray Train + Ray Tune** HPO | Yelp Review Full (5 classes) | `train.py` |
| [`tweet_sentiment_roberta/`](tweet_sentiment_roberta) | RoBERTa fine-tuning, dynamic padding, macro-F1 model selection | TweetEval sentiment (3 classes) | `train.py` |
| [`cefr_word_level_classification/`](cefr_word_level_classification) | **Token classification** with sub-word label alignment and word-level voting | English CEFR word list (A1–C2) | `train.py` |
| [`bart_zero_shot/`](bart_zero_shot) | **Zero-shot classification** with an NLI model | TweetEval sentiment | `zero_shot.py` |
| [`synthetic_data_distilabel/`](synthetic_data_distilabel) | **LLM-generated training data** (distilabel) + SetFit | AG News | `generate_and_train.py` |

`tweet_sentiment_roberta` and `bart_zero_shot` share a dataset, so together they compare **fine-tuning with zero-shot** on the same task.

## How to run

```bash
cd <recipe>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python <entry point> --help
```

Optional environment variables (see `.env.example`): `HF_TOKEN`, `OPENAI_API_KEY` (distilabel only), `WANDB_PROJECT` (enables W&B logging where supported), `RAY_TMPDIR`.

## Expected results

> **Status:** experiments in progress. Each recipe README will report measured numbers (no estimates).

Each recipe prints its evaluation metrics at the end of a run.

## License

MIT (see `LICENSE`). Datasets and pretrained models keep their own licences.
