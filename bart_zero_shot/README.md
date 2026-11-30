# Zero-shot classification with BART-MNLI

Uses `facebook/bart-large-mnli`, a model trained on natural language inference, as a **zero-shot classifier**. The text is the premise and `"This example is {label}."` is the hypothesis; the entailment score tells you whether the label applies. No training data is needed.

Two modes are implemented in `NLIZeroShotClassifier`:
- **single-label**: softmax over the entailment logits of all candidate labels;
- **per-label binary**: entailment vs. contradiction for one label, useful for multi-label tagging.

```bash
pip install -r requirements.txt
python zero_shot.py --text "I really love my life"
python zero_shot.py --evaluate --max-samples 500     # TweetEval sentiment test subset
```

**Expected results**: zero-shot accuracy / macro-F1 on TweetEval sentiment: _TBD (experiments in progress)_. Compare them with the fine-tuned model in `../tweet_sentiment_roberta`.

Credits: Yin, W., Hay, J., & Roth, D. (2019). *Benchmarking Zero-shot Text Classification.* Lewis, M., et al. (2020). *BART.*
