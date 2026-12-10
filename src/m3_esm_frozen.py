"""
M3  Frozen ESM-2 650M embeddings + interaction MLP.

Each of the four sequences is mean-pooled by ESM-2 and never updated. The head
sees the four vectors plus explicit CDR3xpeptide interaction terms (elementwise
product and difference), which is the cheapest way to let a concat-MLP express
"does THIS TCR match THIS peptide" rather than "is this peptide popular".
"""
import sys, json, time, os
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import torch
import torch.nn as nn
from common import load_data, evaluate, seen_val_split, quick_metrics, PROC

TAG = os.environ.get("ESM_TAG", "esm2_t33_650M_UR50D")
EMB = f"{PROC}/emb_{TAG}"


class Head(nn.Module):
    def __init__(self, d, h=512, p=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p))
        # 4 sequences + 4 interaction blocks, all projected to h
        self.mlp = nn.Sequential(
            nn.Linear(h * 8, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(p),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(p),
            nn.Linear(256, 1))

    def forward(self, a, b, p, m):
        a, b, p, m = (self.proj(x) for x in (a, b, p, m))
        feats = [a, b, p, m, a * p, b * p, (b - p).abs(), (a - p).abs()]
        return self.mlp(torch.cat(feats, -1)).squeeze(-1)


def lookup(df, index, E):
    def g(col):
        return np.stack([E[index[s]] if s in index else np.zeros(E.shape[1], np.float32)
                         for s in df[col].fillna("")])
    return [torch.from_numpy(g(c)) for c in ["cdr3a", "cdr3b", "peptide", "hla_pseudo"]]


def run():
    tr, te = load_data()
    E = np.load(f"{EMB}/emb.npy")
    index = json.load(open(f"{EMB}/index.json"))
    print(f"[m3] embeddings {E.shape}")
    mu, sd = E.mean(0, keepdims=True), E.std(0, keepdims=True) + 1e-6
    E = (E - mu) / sd

    fitm, valm = seen_val_split(tr)
    Xtr = lookup(tr, index, E); Xte = lookup(te, index, E)
    y = torch.from_numpy(tr.label.to_numpy().astype(np.float32))
    dev = "cuda"
    fit_idx = np.where(fitm)[0]; val_idx = np.where(valm)[0]

    model = Head(E.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    bs, best, best_state, patience = 1024, -1, None, 0
    t0 = time.time()

    def predict(X, idx=None, bs=8192):
        model.eval(); out = []
        n = len(X[0]) if idx is None else len(idx)
        with torch.no_grad():
            for i in range(0, n, bs):
                sl = slice(i, i + bs)
                args = [x[sl].to(dev) if idx is None else x[idx[sl]].to(dev) for x in X]
                out.append(torch.sigmoid(model(*args)).cpu().numpy())
        return np.concatenate(out)

    for ep in range(12):
        model.train()
        perm = np.random.RandomState(ep).permutation(fit_idx)
        tot = 0.0
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            args = [x[j].to(dev) for x in Xtr]
            loss = lossf(model(*args), y[j].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(j)
        from sklearn.metrics import roc_auc_score
        vs = predict(Xtr, val_idx)
        va = roc_auc_score(tr.label.to_numpy()[val_idx], vs)
        print(f"  ep{ep} loss={tot/len(perm):.4f} seen-val auc={va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if va > best:
            best, best_state, patience = va, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 3:
                break
    model.load_state_dict(best_state)

    seen = quick_metrics(tr.iloc[val_idx], predict(Xtr, val_idx))
    s = predict(Xte)
    evaluate(te, s, "M3_esm_frozen",
             f"Frozen {TAG} mean-pooled embeddings of CDR3a/CDR3b/peptide/HLA-pseudoseq + "
             f"interaction MLP (a*p, b*p, |b-p|, |a-p|). {time.time()-t0:.0f}s",
             extra=seen)


if __name__ == "__main__":
    run()
