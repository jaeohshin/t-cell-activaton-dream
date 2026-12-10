"""
M8  Interaction-map CNN.

Instead of embedding each sequence and fusing late, this builds an explicit
residue-by-residue contact-like map between the CDR3 and the peptide:
for every (CDR3 position i, peptide position j) a vector of pairwise
compatibility channels (BLOSUM62 score, products of Atchley factors). A small
2D CNN reads that map.

This is the cheapest way to get a structure-flavoured inductive bias without
predicting a structure: the model can only express "residue i of this CDR3 is
compatible with residue j of this peptide", not "this epitope is common".
"""
import sys, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from common import load_data, evaluate, seen_val_split, quick_metrics
from features import ATCHLEY, AA

LA, LB, LP, LH = 20, 20, 11, 34
BL62_TXT = """
A R N D C Q E G H I L K M F P S T W Y V
A 4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
R -1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
N -2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
D -2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
C 0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
E -1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
G 0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
H -2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
L -1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
K -1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
M -1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
F -2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
S 1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
T 0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
V 0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4
"""


def blosum_table():
    lines = [l.split() for l in BL62_TXT.strip().splitlines()]
    cols = lines[0]
    M = np.zeros((21, 21), dtype=np.float32)
    ci = {a: AA.index(a) for a in cols}
    for row in lines[1:]:
        r = ci[row[0]]
        for a, v in zip(cols, row[1:]):
            M[r, ci[a]] = float(v)
    return M / 4.0          # roughly unit scale


BL = blosum_table()
ATCH = np.zeros((21, 5), dtype=np.float32)
for a, v in ATCHLEY.items():
    ATCH[AA.index(a)] = v


def encode(seqs, L):
    """sequence -> int codes, 20 = pad"""
    out = np.full((len(seqs), L), 20, dtype=np.int64)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s[:L]):
            out[i, j] = AA.index(c) if c in AA else 20
    return out


class InterCNN(nn.Module):
    def __init__(self, ch=6, w=64):
        super().__init__()
        self.bl = nn.Parameter(torch.from_numpy(np.pad(BL, ((0, 1), (0, 1)))), requires_grad=False)
        self.at = nn.Parameter(torch.from_numpy(np.pad(ATCH, ((0, 1), (0, 0)))), requires_grad=False)
        self.cnn = nn.Sequential(
            nn.Conv2d(ch, w, 3, padding=1), nn.BatchNorm2d(w), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.GELU())
        self.hla = nn.Sequential(nn.Linear(LH * 5, 128), nn.LayerNorm(128), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(4 * w + 128, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 1))

    def map_(self, t, p):
        """t:(B,Lt) p:(B,Lp) -> (B,C,Lt,Lp)"""
        bl = self.bl[t][:, :, None, :].expand(-1, -1, p.shape[1], -1)
        bl = torch.gather(bl, 3, p[:, None, :, None].expand(-1, t.shape[1], -1, -1)).squeeze(-1)
        at = self.at[t]                      # B,Lt,5
        ap = self.at[p]                      # B,Lp,5
        prod = at[:, :, None, :] * ap[:, None, :, :]        # B,Lt,Lp,5
        return torch.cat([bl.unsqueeze(-1), prod], -1).permute(0, 3, 1, 2)

    def branch(self, t, p):
        x = self.cnn(self.map_(t, p))
        return torch.cat([x.amax(dim=(2, 3)), x.mean(dim=(2, 3))], -1)

    def forward(self, a, b, p, h):
        f = torch.cat([self.branch(b, p), self.branch(a, p),
                       self.hla(self.at[h].flatten(1))], -1)
        return self.head(f).squeeze(-1)


def run():
    tr, te = load_data()
    dev = "cuda"
    def pack(df):
        return [torch.from_numpy(encode(df.cdr3a.fillna(""), LA)),
                torch.from_numpy(encode(df.cdr3b, LB)),
                torch.from_numpy(encode(df.peptide, LP)),
                torch.from_numpy(encode(df.hla_pseudo, LH))]
    Xtr, Xte = pack(tr), pack(te)
    y = torch.from_numpy(tr.label.to_numpy().astype(np.float32))
    fitm, valm = seen_val_split(tr)
    fit_idx, val_idx = np.where(fitm)[0], np.where(valm)[0]

    model = InterCNN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    bs, t0, best, best_state, bad = 1024, time.time(), -1, None, 0

    def predict(X, idx=None, bs=8192):
        model.eval(); out = []
        n = len(X[0]) if idx is None else len(idx)
        with torch.no_grad():
            for i in range(0, n, bs):
                sl = slice(i, i + bs)
                args = [x[sl].to(dev) if idx is None else x[idx[sl]].to(dev) for x in X]
                out.append(torch.sigmoid(model(*args)).cpu().numpy())
        return np.concatenate(out)

    for ep in range(15):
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
            if bad >= 3:
                break
    model.load_state_dict(best_state)
    seen = quick_metrics(tr.iloc[val_idx], predict(Xtr, val_idx))
    evaluate(te, predict(Xte), "M8_interaction_cnn",
             "2D CNN over CDR3xpeptide interaction maps (BLOSUM62 + Atchley outer products), "
             f"separate alpha/beta branches, HLA pseudoseq side input. {time.time()-t0:.0f}s",
             extra=seen)


if __name__ == "__main__":
    run()
