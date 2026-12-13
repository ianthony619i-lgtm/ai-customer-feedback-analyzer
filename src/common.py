import json, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
SEED = 42

def seed_all():
    random.seed(SEED); np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
    except ImportError:
        pass

def load(split):
    df = pd.read_csv(DATA / "reviews.csv", keep_default_na=False)
    return df[df.split == split].reset_index(drop=True)

def class_weights(y):
    return len(y) / (2 * np.bincount(y, minlength=2))

def save_metrics(name, y, pred):
    """label 0 = negative, 1 = positive"""
    r = classification_report(y, pred, labels=[0, 1], target_names=["negative", "positive"],
                              output_dict=True, zero_division=0)
    out = {"model": name, "macro_f1": r["macro avg"]["f1-score"],
           "neg_precision": r["negative"]["precision"], "neg_recall": r["negative"]["recall"],
           "pos_precision": r["positive"]["precision"], "pos_recall": r["positive"]["recall"],
           "accuracy": float(np.mean(np.asarray(y) == np.asarray(pred))),
           "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
