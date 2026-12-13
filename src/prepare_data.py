"""Download, clean, label, and split by product (80/10/10)."""
import argparse, html, json, re
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from common import DATA, SEED

def clean(s):
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"[^A-Za-z0-9.,!?'\"$%()\- ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="local .jsonl (default: download)")
    ap.add_argument("--n", type=int, default=100_000)
    args = ap.parse_args()
    path = args.input
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("McAuley-Lab/Amazon-Reviews-2023",
                               "raw/review_categories/Appliances.jsonl", repo_type="dataset")
    df = pd.read_json(path, lines=True, nrows=args.n)
    stats = {"loaded": len(df), "three_star": int((df.rating == 3).sum())}
    df = df[df.rating != 3].copy()
    df["text"] = (df.title.fillna("") + ". " + df.text.fillna("")).map(clean)
    before = len(df)
    df = df[df.text.str.contains("[A-Za-z]")]
    stats["empty"] = before - len(df)
    before = len(df)
    df = df[~df.text.str.lower().duplicated()].reset_index(drop=True)
    stats["duplicates"] = before - len(df)
    df["label"] = (df.rating >= 4).astype(int)
    df["product_id"] = df.parent_asin

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, rest = next(split.split(df, groups=df.product_id))
    half = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    val, test = next(half.split(rest, groups=df.product_id.iloc[rest]))
    df["split"] = "train"
    df.loc[rest[val], "split"] = "val"
    df.loc[rest[test], "split"] = "test"

    DATA.mkdir(exist_ok=True)
    df[["product_id", "text", "label", "split"]].to_csv(DATA / "reviews.csv", index=False)
    stats["kept"] = len(df)
    stats["negative"], stats["positive"] = int((df.label == 0).sum()), int((df.label == 1).sum())
    stats["split_sizes"] = df.split.value_counts().to_dict()
    (DATA.parent / "results").mkdir(exist_ok=True)
    (DATA.parent / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)

    neg = df[df.label == 0]
    sample = neg.sample(min(600, len(neg)), random_state=SEED)[["product_id", "text", "split"]]
    for col in ["quality", "delivery", "size", "price", "service"]:
        sample[col] = ""
    sample.to_csv(DATA / "to_label.csv", index=False)

if __name__ == "__main__":
    main()
