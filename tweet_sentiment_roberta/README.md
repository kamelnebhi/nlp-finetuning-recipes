# Tweet sentiment with RoBERTa

Fine-tunes `FacebookAI/roberta-base` on the **TweetEval sentiment** task ([`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), subset `sentiment`, 3 classes: negative / neutral / positive). It uses dynamic padding, selects the best checkpoint on validation macro-F1, and reports test results with a per-class report.

```bash
pip install -r requirements.txt
python train.py --epochs 3
```

TweetEval's official metric for this task is **macro-averaged recall**; the script prints it in the classification report.

**Expected results** (test): accuracy / macro-F1 / macro recall: _TBD (experiments in progress)_. The TweetEval paper reports its own RoBERTa baselines for comparison.

Credits: Barbieri, F., et al. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.*
