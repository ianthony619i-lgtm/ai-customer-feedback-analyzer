"""Multi-label complaint classifier trained on data/labeled.csv (1 = applies, blank = no)."""
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from common import DATA, MODELS, RESULTS

COLS = ["quality", "delivery", "size", "price", "service"]
df = pd.read_csv(DATA / "labeled.csv")
df[COLS] = df[COLS].fillna(0).astype(int)
tr, te = df[df.split == "train"], df[df.split == "test"]
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                      OneVsRestClassifier(LogisticRegression(C=5, class_weight="balanced", max_iter=1000)))
model.fit(tr.text, tr[COLS])
report = classification_report(te[COLS], model.predict(te.text), target_names=COLS,
                               output_dict=True, zero_division=0)
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
joblib.dump(model, MODELS / "categories.joblib")
(RESULTS / "categories.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
