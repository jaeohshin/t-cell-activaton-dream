"""
M10 NetTCR-2.2 style CNN, reimplemented in PyTorch.

NetTCR is the reference architecture in this field: BLOSUM-encoded sequences,
parallel Conv1D kernels of width 1/3/5/7/9, global max pooling, one dense layer.
The released code is TensorFlow and wants CDR1/CDR2 sequences looked up from
IMGT. We could not obtain that lookup offline, so CDR1/2 are represented by
their V-gene identity instead -- which is exactly the proxy the challenge brief
suggests, and is noted as a deviation from the published model.

Architecture otherwise follows CNN_CDR123_global_max: 16 filters per kernel
width per sequence, concat, dropout, dense(64), sigmoid.
"""
import sys, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from common import load_data, evaluate, seen_val_split, quick_metrics
from m8_interaction_cnn import blosum_table, encode
from features import AA

LA, LB, LP, LH = 22, 23, 12, 34
KS = (1, 3, 5, 7, 9)
NF = 16


class BlosumEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        # blosum_table() is already 21x21: row/col 20 is the padding symbol (all zeros)
        self.register_buffer("tab", torch.from_numpy(blosum_table()))

    def forward(self, x):
        return self.tab[x].transpose(1, 2)        # B, 21, L


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(21, NF, k, padding=k // 2) for k in KS])

    def forward(self, x):
        return torch.cat([c(x).relu().amax(-1) for c in self.convs], -1)   # B, NF*5


class NetTCR(nn.Module):
    def __init__(self, n_v, n_j, drop=0.6):
        super().__init__()
        self.emb = BlosumEmbed()
        self.bp, self.ba, self.bb, self.bh = Branch(), Branch(), Branch(), Branch()
        self.vemb = nn.Embedding(n_v, 16)
        self.jemb = nn.Embedding(n_j, 8)
        d = 4 * NF * len(KS) + 2 * 16 + 2 * 8
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 64), nn.Sigmoid(),
                                  nn.Linear(64, 1))

    def forward(self, a, b, p, h, va, vb, ja, jb):
        f = torch.cat([self.bp(self.emb(p)), self.ba(self.emb(a)),
                       self.bb(self.emb(b)), self.bh(self.emb(h)),
                       self.vemb(va), self.vemb(vb), self.jemb(ja), self.jemb(jb)], -1)
        return self.head(f).squeeze(-1)


def run():
    tr, te = load_data()
    both = pd.concat([tr, te], ignore_index=True)
    vcat = pd.Categorical(pd.concat([both.va, both.vb]).fillna("NA"))
    jcat = pd.Categorical(pd.concat([both.ja, both.jb]).fillna("NA"))
    vmap = {c: i for i, c in enumerate(vcat.categories)}
    jmap = {c: i for i, c in enumerate(jcat.categories)}

    def pack(df):
        g = lambda col, m: torch.from_numpy(df[col].fillna("NA").map(m).fillna(0).to_numpy().astype(np.int64))
        return [torch.from_numpy(encode(df.cdr3a.fillna(""), LA)),
                torch.from_numpy(encode(df.cdr3b, LB)),
                torch.from_numpy(encode(df.peptide, LP)),
                torch.from_numpy(encode(df.hla_pseudo, LH)),
                g("va", vmap), g("vb", vmap), g("ja", jmap), g("jb", jmap)]

    Xtr, Xte = pack(tr), pack(te)
    y = torch.from_numpy(tr.label.to_numpy().astype(np.float32))
    fitm, valm = seen_val_split(tr)
    fit_idx, val_idx = np.where(fitm)[0], np.where(valm)[0]
    dev = "cuda"
    model = NetTCR(len(vmap), len(jmap)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    bs, t0, best, best_state, bad = 1024, time.time(), -1, None, 0

    def predict(X, idx=None, bs=16384):
        model.eval(); out = []
        n = len(X[0]) if idx is None else len(idx)
        with torch.no_grad():
            for i in range(0, n, bs):
                sl = slice(i, i + bs)
                args = [x[sl].to(dev) if idx is None else x[idx[sl]].to(dev) for x in X]
                out.append(torch.sigmoid(model(*args)).cpu().numpy())
        return np.concatenate(out)

    for ep in range(30):
        model.train()
        perm = np.random.RandomState(ep).permutation(fit_idx)
        tot = 0.0
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            args = [x[j].to(dev) for x in Xtr]
            loss = lossf(model(*args), y[j].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(j)
        va = roc_auc_score(tr.label.to_numpy()[val_idx], predict(Xtr, val_idx))
        print(f"  ep{ep} loss={tot/len(perm):.4f} seen-val auc={va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if va > best:
            best, best_state, bad = va, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(best_state)
    seen = quick_metrics(tr.iloc[val_idx], predict(Xtr, val_idx))
    evaluate(te, predict(Xte), "M10_nettcr_style",
             "NetTCR-2.2 style CNN reimplemented in PyTorch (BLOSUM62 encoding, Conv1D widths "
             "1/3/5/7/9 x 16 filters, global max pool, dense-64). CDR1/2 replaced by V-gene "
             f"embeddings (no IMGT lookup available offline). {time.time()-t0:.0f}s", extra=seen)


if __name__ == "__main__":
    run()
