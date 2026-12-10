"""
M7  Two-tower contrastive model (InfoNCE).

A TCR tower and a pMHC tower are trained to put matching pairs close in a shared
space, with the other positives in the batch as negatives. Unlike a classifier,
nothing in the objective rewards learning which epitopes are frequent -- the
model is forced to learn a matching rule, which is the inductive bias people
reach for when the test classes are unseen.

Trained on positives only; the supplied negatives are used for evaluation only.
"""
import sys, json, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from common import load_data, evaluate, seen_val_split, quick_metrics, PROC

TAG = "esm2_t33_650M_UR50D"


class Tower(nn.Module):
    def __init__(self, din, d=256, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, 768), nn.LayerNorm(768), nn.GELU(), nn.Dropout(p),
            nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(p),
            nn.Linear(512, d))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def run():
    tr, te = load_data()
    E = np.load(f"{PROC}/emb_{TAG}/emb.npy")
    idx = json.load(open(f"{PROC}/emb_{TAG}/index.json"))
    mu, sd = E.mean(0, keepdims=True), E.std(0, keepdims=True) + 1e-6
    E = ((E - mu) / sd).astype(np.float32)
    dev = "cuda"
    Et = torch.from_numpy(E).to(dev)

    def ids(df, col):
        z = np.zeros(len(df), dtype=np.int64)
        for i, s in enumerate(df[col].fillna("")):
            z[i] = idx.get(s, -1)
        return torch.from_numpy(z).to(dev)

    def pack(df):
        return {c: ids(df, c) for c in ["cdr3a", "cdr3b", "peptide", "hla_pseudo"]}

    ZERO = torch.zeros(E.shape[1], device=dev)

    def emb(t):
        out = torch.where((t >= 0).unsqueeze(-1), Et[t.clamp(min=0)], ZERO)
        return out

    fitm, valm = seen_val_split(tr)
    fit = tr[fitm & (tr.label == 1).to_numpy()].reset_index(drop=True)
    val = tr[valm].reset_index(drop=True)
    print(f"[m7] contrastive on {len(fit)} positives; seen-val {len(val)}; test {len(te)}")

    Pfit, Pval, Pte = pack(fit), pack(val), pack(te)
    d = E.shape[1]
    tcr_tower = Tower(2 * d).to(dev)
    pmhc_tower = Tower(2 * d).to(dev)
    logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(list(tcr_tower.parameters()) + list(pmhc_tower.parameters()) + [logit_scale],
                            lr=3e-4, weight_decay=1e-2)

    def towers(P, sl):
        t = torch.cat([emb(P["cdr3a"][sl]), emb(P["cdr3b"][sl])], -1)
        m = torch.cat([emb(P["peptide"][sl]), emb(P["hla_pseudo"][sl])], -1)
        return tcr_tower(t), pmhc_tower(m)

    def score(P, n, bs=16384):
        tcr_tower.eval(); pmhc_tower.eval(); out = []
        with torch.no_grad():
            for i in range(0, n, bs):
                sl = slice(i, i + bs)
                a, b = towers(P, sl)
                out.append((a * b).sum(-1).cpu().numpy())
        return np.concatenate(out)

    bs, t0, best, best_state = 512, time.time(), -1, None
    for ep in range(25):
        tcr_tower.train(); pmhc_tower.train()
        perm = torch.randperm(len(fit), device=dev)
        tot = 0.0
        for i in range(0, len(fit) - bs + 1, bs):
            j = perm[i:i + bs]
            a, b = towers(Pfit, j)
            logits = logit_scale.exp().clamp(max=100) * a @ b.T
            # peptides repeat inside a batch: mask duplicates so they are not false negatives
            pep = Pfit["peptide"][j]
            same = (pep.unsqueeze(0) == pep.unsqueeze(1))
            eye = torch.eye(len(j), dtype=torch.bool, device=dev)
            logits = logits.masked_fill(same & ~eye, -1e4)
            tgt = torch.arange(len(j), device=dev)
            loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(j)
        vs = score(Pval, len(val))
        va = roc_auc_score(val.label, vs)
        print(f"  ep{ep} loss={tot/len(fit):.4f} seen-val auc={va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if va > best:
            best = va
            best_state = ({k: v.detach().clone() for k, v in tcr_tower.state_dict().items()},
                          {k: v.detach().clone() for k, v in pmhc_tower.state_dict().items()})
    tcr_tower.load_state_dict(best_state[0]); pmhc_tower.load_state_dict(best_state[1])

    seen = quick_metrics(val, score(Pval, len(val)))
    s = score(Pte, len(te))
    evaluate(te, s, "M7_contrastive",
             "Two-tower InfoNCE on frozen ESM-2 embeddings: TCR tower (CDR3a+CDR3b) vs "
             "pMHC tower (peptide+HLA pseudoseq), in-batch negatives with duplicate-peptide "
             f"masking, trained on positives only. {time.time()-t0:.0f}s", extra=seen)


if __name__ == "__main__":
    run()
