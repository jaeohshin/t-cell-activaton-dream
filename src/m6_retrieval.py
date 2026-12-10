"""
M6  Nearest-neighbour retrieval -- no learning at all.

score(TCR, peptide) = max over training positives of  sim_TCR x sim_peptide

This is the explicit test of the claim in the challenge brief that similarity
search and memorisation break on unseen peptides. It is also what a trained
model silently falls back on when it has nothing better, so knowing its number
tells you how much of a learned model's score is just retrieval.

sim_TCR     cosine of ESM-2 CDR3b embeddings (plus CDR3a, averaged)
sim_peptide 1 - normalised Levenshtein distance
"""
import sys, json, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import torch
from common import load_data, evaluate, PROC

TAG = "esm2_t33_650M_UR50D"


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def run():
    tr, te = load_data()
    E = np.load(f"{PROC}/emb_{TAG}/emb.npy")
    idx = json.load(open(f"{PROC}/emb_{TAG}/index.json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    En = torch.from_numpy(E).to(dev)
    En = En / En.norm(dim=1, keepdim=True).clamp(min=1e-6)

    pos = tr[tr.label == 1].reset_index(drop=True)
    train_peps = sorted(pos.peptide.unique())
    pep_code = {p: i for i, p in enumerate(train_peps)}
    pos_pep = torch.tensor([pep_code[p] for p in pos.peptide], device=dev)

    Z = torch.zeros(1, En.shape[1], device=dev)          # missing alpha chain -> similarity 0
    Epad = torch.cat([En, Z], 0)
    MISS = En.shape[0]

    def rows_emb(df):
        b = torch.tensor([idx[s] for s in df.cdr3b], device=dev)
        a = torch.tensor([idx.get(s, MISS) for s in df.cdr3a.fillna("")], device=dev)
        return Epad[b], Epad[a]

    Pb, Pa = rows_emb(pos)
    t0 = time.time()

    # peptide-peptide similarity, test x train
    test_peps = sorted(te.peptide.unique())
    S_pep = torch.tensor(
        [[1.0 - lev(tp, rp) / max(len(tp), len(rp)) for rp in train_peps] for tp in test_peps],
        device=dev, dtype=torch.float32)
    print(f"[m6] peptide sim {tuple(S_pep.shape)}, max off-cluster sim={float(S_pep.max()):.3f}")

    # unique test TCRs
    te_key = te.cdr3a.fillna("") + "|" + te.cdr3b
    uniq = te_key.drop_duplicates()
    ud = te.loc[uniq.index]
    Ub, Ua = rows_emb(ud)
    print(f"[m6] {len(ud)} unique test TCRs vs {len(pos)} training positives", flush=True)

    # for each unique test TCR, best TCR similarity to the positives of each train peptide
    best = torch.full((len(ud), len(train_peps)), -1.0, device=dev)
    CH = 512
    for i in range(0, len(ud), CH):
        sb = Ub[i:i + CH] @ Pb.T
        sa = Ua[i:i + CH] @ Pa.T
        sim = 0.65 * sb + 0.35 * sa           # beta carries most of the specificity
        best[i:i + CH] = torch.full((sim.shape[0], len(train_peps)), -1.0, device=dev) \
            .index_reduce_(1, pos_pep, sim, "amax", include_self=True)
        if i % (CH * 40) == 0:
            print(f"  {i}/{len(ud)} ({time.time()-t0:.0f}s)", flush=True)

    key2row = {k: i for i, k in enumerate(uniq)}
    tp_code = {p: i for i, p in enumerate(test_peps)}
    r = torch.tensor([key2row[k] for k in te_key], device=dev)
    c = torch.tensor([tp_code[p] for p in te.peptide], device=dev)
    scores = (best[r] * S_pep[c]).max(dim=1).values.cpu().numpy()

    evaluate(te, scores, "M6_retrieval",
             "Training-free nearest neighbour: max over training positives of "
             "(0.65*cos ESM CDR3b + 0.35*cos ESM CDR3a) x (1 - normalised Levenshtein peptide distance). "
             f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
