"""Build comparison table and plot from results/*.json."""
import json
import matplotlib
matplotlib.use("Agg")
import pandas as pd
from common import RESULTS

rows = [json.loads(p.read_text()) for n in ["baseline", "cnn", "distilbert"]
        if (p := RESULTS / f"{n}.json").exists()]
df = pd.DataFrame(rows).drop(columns="confusion_matrix").set_index("model")
df.to_csv(RESULTS / "comparison.csv")
print(df.round(4).to_string())
ax = df[["macro_f1", "neg_precision", "neg_recall"]].plot.bar(rot=0, ylim=(0, 1))
ax.figure.tight_layout()
ax.figure.savefig(RESULTS / "comparison.png", dpi=200)
