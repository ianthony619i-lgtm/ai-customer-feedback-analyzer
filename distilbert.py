"""Fine-tune DistilBERT. Use a GPU (Colab)."""
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from common import MODELS, class_weights, load, save_metrics, seed_all

NAME, MAXLEN, EPOCHS, BATCH, LR = "distilbert-base-uncased", 128, 2, 32, 2e-5

def main():
    seed_all()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, te = load("train"), load("val"), load("test")
    tk = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)

    def loader(df, shuffle=False):
        def collate(b):
            texts, labels = zip(*b)
            enc = tk(list(texts), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            return enc, torch.tensor(labels)
        return DataLoader(list(zip(df.text, df.label)), batch_size=BATCH, shuffle=shuffle, collate_fn=collate)

    train_dl, val_dl, test_dl = loader(tr, True), loader(va), loader(te)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(train_dl) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(tr.label), dtype=torch.float, device=dev))

    @torch.no_grad()
    def predict(dl):
        model.eval()
        return [p for enc, _ in dl for p in model(**enc.to(dev)).logits.argmax(1).tolist()]

    out = MODELS / "distilbert"
    best = -1
    for ep in range(EPOCHS):
        model.train()
        for enc, y in train_dl:
            opt.zero_grad()
            loss_fn(model(**enc.to(dev)).logits, y.to(dev)).backward()
            opt.step()
            sched.step()
        f1 = f1_score(va.label, predict(val_dl), average="macro")
        print(f"epoch {ep + 1} val macro-F1={f1:.4f}")
        if f1 > best:
            best = f1
            model.save_pretrained(out)
            tk.save_pretrained(out)
    model = AutoModelForSequenceClassification.from_pretrained(out).to(dev)
    save_metrics("distilbert", te.label, predict(test_dl))

if __name__ == "__main__":
    main()
