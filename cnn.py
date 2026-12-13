import re
from collections import Counter
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from common import MODELS, class_weights, load, save_metrics, seed_all

MAXLEN, EPOCHS, BATCH = 200, 5, 64
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())

class TextCNN(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 128, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(128, 100, k) for k in (3, 4, 5))
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(300, 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        return self.fc(self.drop(torch.cat([c(e).relu().amax(2) for c in self.convs], 1)))

def main():
    seed_all()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, te = load("train"), load("val"), load("test")
    counts = Counter(w for t in tr.text for w in tok(t))
    vocab = {w: i + 2 for i, (w, c) in enumerate(counts.most_common(30_000)) if c >= 2}

    def loader(df, shuffle=False):
        ids = []
        for t in df.text:
            s = [vocab.get(w, 1) for w in tok(t)][:MAXLEN]
            ids.append(s + [0] * (MAXLEN - len(s)))
        return DataLoader(TensorDataset(torch.tensor(ids), torch.tensor(df.label.values)),
                          batch_size=BATCH, shuffle=shuffle)

    train_dl, val_dl, test_dl = loader(tr, True), loader(va), loader(te)
    model = TextCNN(len(vocab) + 2).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(tr.label), dtype=torch.float, device=dev))

    @torch.no_grad()
    def predict(dl):
        model.eval()
        return [p for x, _ in dl for p in model(x.to(dev)).argmax(1).tolist()]

    MODELS.mkdir(exist_ok=True)
    best = -1
    for ep in range(EPOCHS):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss_fn(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        f1 = f1_score(va.label, predict(val_dl), average="macro")
        print(f"epoch {ep + 1} val macro-F1={f1:.4f}")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), MODELS / "cnn.pt")
    model.load_state_dict(torch.load(MODELS / "cnn.pt", map_location=dev))
    save_metrics("cnn", te.label, predict(test_dl))

if __name__ == "__main__":
    main()
