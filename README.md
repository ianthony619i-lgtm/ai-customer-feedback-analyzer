# AI-Powered Customer Feedback Analyzer
CS 450 term project (Fall 2026). Sentiment, complaint category, priority and suggested action for product reviews.

**Team:** Anthony Diego, Tobias Decoster, Angel Davila, Yingrui Chen, Ron Chemla

## Setup
Python 3.10+. A GPU (e.g. Colab) is recommended for DistilBERT.

    pip install -r requirements.txt

## Reproduce
Run from the repository root:

    python src/prepare_data.py   # data/reviews.csv, data/to_label.csv, results/data_stats.json
    python src/baseline.py       # TF-IDF + logistic regression
    python src/cnn.py            # text CNN
    python src/distilbert.py     # fine-tuned DistilBERT
    # hand label data/to_label.csv (1 = applies), save as data/labeled.csv
    python src/categories.py     # complaint categories
    python src/evaluate.py       # results/comparison.csv and .png
    python src/app.py            # demo

## Outputs
Metrics are written to `results/` as JSON (macro-F1, per-class precision/recall, accuracy, confusion matrix).

## Notes
Labels come from star ratings (1-2 negative, 4-5 positive, 3 excluded). Splits are by product. Seed 42.
