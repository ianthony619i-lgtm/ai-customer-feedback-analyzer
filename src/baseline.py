import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from common import MODELS, SEED, load, save_metrics, seed_all

seed_all()
tr, va, te = load("train"), load("val"), load("test")
best, best_f1 = None, -1
for c in [0.1, 1, 10]:
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000),
                      LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=SEED))
    m.fit(tr.text, tr.label)
    f1 = f1_score(va.label, m.predict(va.text), average="macro")
    print(f"C={c} val macro-F1={f1:.4f}")
    if f1 > best_f1:
        best, best_f1 = m, f1
MODELS.mkdir(exist_ok=True)
joblib.dump(best, MODELS / "baseline.joblib")
save_metrics("baseline", te.label, best.predict(te.text))
