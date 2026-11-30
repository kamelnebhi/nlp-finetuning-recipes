# Word-level CEFR classification

Predicts the CEFR level (A1–C2) of English words with a BERT **token-classification** head, trained on [`Alex123321/english_cefr_dataset`](https://huggingface.co/datasets/Alex123321/english_cefr_dataset) (Apache-2.0).

- Each word is tokenised separately, and all of its sub-word tokens get the word's label. Special tokens are masked with `-100`.
- Evaluation aggregates sub-word predictions back to one label per word by majority vote, then reports accuracy, QWK and a per-level report.
- `--predict "<sentence>"` tags every word of a sentence with a CEFR level, which is useful for highlighting advanced vocabulary in learner writing.

```bash
pip install -r requirements.txt
python train.py --epochs 5 --predict "The ubiquitous smartphone changed everything"
```

**Expected results** (test): word-level accuracy / QWK: _TBD (experiments in progress)_.
