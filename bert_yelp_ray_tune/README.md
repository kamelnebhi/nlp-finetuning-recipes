# BERT on Yelp reviews with Ray Train + Ray Tune

Five-class star-rating prediction on [`Yelp/yelp_review_full`](https://huggingface.co/datasets/Yelp/yelp_review_full) with `bert-base-uncased`.

- `--mode single`: a plain `Trainer` baseline.
- `--mode tune`: wraps the Hugging Face `Trainer` in a Ray Train `TorchTrainer` (`prepare_trainer`, `RayTrainReportCallback`, streaming Ray Datasets) and runs a **Ray Tune** search over learning rate, weight decay and epochs. The best trial is selected on eval loss.

```bash
pip install -r requirements.txt
python train.py --mode single --train-samples 2000 --eval-samples 1000
python train.py --mode tune --num-samples 8 --num-workers 1
```

Set `RAY_TMPDIR` to move Ray's temporary files, for example onto a larger disk.

**Expected results**: accuracy on the evaluation subset, plus `outputs/bert_yelp/tune_results.csv` with one row per trial. _TBD (experiments in progress)._

Credits: based on the Ray documentation example *"Fine-tune a Hugging Face Transformers model with Ray Train"*.
