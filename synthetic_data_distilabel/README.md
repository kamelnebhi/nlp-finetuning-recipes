# Synthetic text-classification data with distilabel

Generates labelled training data with an LLM through [distilabel](https://github.com/argilla-io/distilabel)'s `GenerateTextClassificationData` task. A **SetFit** classifier is then trained on the synthetic examples only and evaluated on *real* AG News test data. This measures how far LLM-generated data can stand in for human labels.

- 32 topic tasks and 8 fact/opinion tasks are built from the AG News labels (*World, Sports, Business, Sci/Tech*).
- Each task is generated at 3 difficulty × 3 clarity levels for diversity.
- The LLM is OpenAI (`OPENAI_API_KEY`) or a Hugging Face Inference endpoint (`HF_TOKEN`).

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...        # or HF_TOKEN=... with --llm hf
python generate_and_train.py --llm openai --model gpt-4o-mini --num-generations 2
```

Outputs: `outputs/synthetic_ag_news/synthetic.jsonl` (gitignored) and the accuracy on a real AG News test sample.

**Expected results**: number of synthetic examples per label and SetFit accuracy on real data: _TBD (experiments in progress)_. Generation costs API credits.

Credits: adapted from the distilabel documentation tutorial *"Generate synthetic text classification data"* (Argilla / Hugging Face). Task design follows Wang, L., et al. (2024). *Improving Text Embeddings with Large Language Models.*
