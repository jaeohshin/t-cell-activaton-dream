"""
M16 -- ERGO-II (Springer, Tickotsky & Louzoun, Front. Immunol. 2021), the fourth
public model, both as the authors released it and retrained by us on our
epitope-disjoint split.

ERGO-II's idea. Where NetTCR convolves over fixed CDR windows, ERGO-II encodes
each CDR3 as a whole sequence with a learned encoder (a padding autoencoder
pretrained on unlabelled TCRs, or an LSTM), encodes the peptide with its own
LSTM, and turns the categorical covariates -- Va, Ja, Vb, Jb, the HLA allele and
the T-cell class -- into learned embeddings. Everything is concatenated into one
MLP. Two MLP heads exist, one for pairs that have a TCRa and one for pairs that
do not, so half-observed data is still usable. The released configuration
("eajht") is: AE encoder, alpha used, V/J used, MHC used, T-cell type used.

What this file does.
  M16r_ergo2_released_vdjdb : the authors' vdjdb checkpoint, scored on our test
  M16r_ergo2_released_mcpas : the authors' McPAS checkpoint, scored on our test
  M16_ergo2_retrained       : identical architecture, trained by us on our split

The two released runs are leakage-controlled the same way as M14r: we report the
minimum Levenshtein distance from each of our test peptides to the peptides in
the checkpoint's own training pickle, and we break the macro score down by it.
The retrained run is the clean comparison, because our train split is >=5 edits
from every test peptide.

The architecture below is copied verbatim from the authors' ERGOLightning
(Trainer.py) with only the PyTorch-Lightning wrapper removed: the released
state_dicts load into it unchanged, which is the check that nothing drifted.
"""
import os, sys, json, pickle, time
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

EG = "/data/work/dream/external/ERGO-II"
sys.path.insert(0, EG)
sys.path.insert(0, "/data/work/dream/src")
os.chdir(EG)                      # their Loader resolves Samples/ relatively

from Loader import SignedPairsDataset, get_index_dicts          # noqa: E402
from Models import AE_Encoder, LSTM_Encoder                     # noqa: E402

# Their Models.py calls torch.load(ae_file) with no map_location and was written
# before weights_only defaulted to True, so the shipped autoencoder weights will
# not load on a modern torch. Wrap the loader rather than edit their source, so
# the architecture we compare against stays byte-identical to the release.
_torch_load = torch.load


def _load_compat(*a, **kw):
    kw.setdefault("map_location", "cpu")
    kw.setdefault("weights_only", False)
    return _torch_load(*a, **kw)


torch.load = _load_compat

# Likewise, pack_padded_sequence now insists that `lengths` live on the CPU.
_pack = nn.utils.rnn.pack_padded_sequence


def _pack_compat(input, lengths, *a, **kw):
    if torch.is_tensor(lengths):
        lengths = lengths.detach().to("cpu", torch.int64)
    return _pack(input, lengths, *a, **kw)


nn.utils.rnn.pack_padded_sequence = _pack_compat
torch.nn.utils.rnn.pack_padded_sequence = _pack_compat

# ...and pad_packed_sequence hands the lengths back on the CPU, which their
# lstm_pass then indexes with a GPU permutation. Put them back on the output's
# device. Neither shim touches any parameter or any arithmetic.
_unpack = nn.utils.rnn.pad_packed_sequence


def _unpack_compat(sequence, *a, **kw):
    out, lengths = _unpack(sequence, *a, **kw)
    return out, lengths.to(out.device)


nn.utils.rnn.pad_packed_sequence = _unpack_compat
torch.nn.utils.rnn.pad_packed_sequence = _unpack_compat

ROOT = "/data/work/dream"
BENCH = f"{ROOT}/data/processed/tap_benchmark.csv"
RES = f"{ROOT}/results"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

HP = dict(tcr_encoding_model="AE", cat_encoding="embedding", use_alpha=True,
          use_vj=True, use_mhc=True, use_t_type=True, aa_embedding_dim=10,
          cat_embedding_dim=50, lstm_dim=500, encoding_dim=100, lr=1e-3,
          wd=1e-5, dropout=0.1)


class ERGOCore(nn.Module):
    """ERGOLightning without Lightning. Layer names are unchanged so that the
    authors' released state_dicts load with strict=True."""

    def __init__(self, hp, v_vocab_size, j_vocab_size, mhc_vocab_size):
        super().__init__()
        for k, v in hp.items():
            setattr(self, k, v)
        self.dropout_rate = hp["dropout"]
        self.v_vocab_size, self.j_vocab_size = v_vocab_size, j_vocab_size
        self.mhc_vocab_size = mhc_vocab_size

        if self.tcr_encoding_model == "AE":
            if self.use_alpha:
                self.tcra_encoder = AE_Encoder(encoding_dim=self.encoding_dim,
                                               tcr_type="alpha", max_len=34)
            self.tcrb_encoder = AE_Encoder(encoding_dim=self.encoding_dim, tcr_type="beta")
        else:
            if self.use_alpha:
                self.tcra_encoder = LSTM_Encoder(self.aa_embedding_dim, self.lstm_dim,
                                                 self.dropout_rate)
            self.tcrb_encoder = LSTM_Encoder(self.aa_embedding_dim, self.lstm_dim,
                                             self.dropout_rate)
            self.encoding_dim = self.lstm_dim
        self.pep_encoder = LSTM_Encoder(self.aa_embedding_dim, self.lstm_dim, self.dropout_rate)

        if self.cat_encoding == "embedding":
            if self.use_vj:
                self.v_embedding = nn.Embedding(v_vocab_size, self.cat_embedding_dim, padding_idx=0)
                self.j_embedding = nn.Embedding(j_vocab_size, self.cat_embedding_dim, padding_idx=0)
            if self.use_mhc:
                self.mhc_embedding = nn.Embedding(mhc_vocab_size, self.cat_embedding_dim,
                                                  padding_idx=0)

        mlp_input_size = self.lstm_dim + self.encoding_dim
        if self.use_vj:
            mlp_input_size += 2 * self.cat_embedding_dim
        if self.use_mhc:
            mlp_input_size += self.cat_embedding_dim
        if self.use_t_type:
            mlp_input_size += 1
        self.mlp_dim1 = mlp_input_size
        self.hidden_layer1 = nn.Linear(self.mlp_dim1, int(np.sqrt(self.mlp_dim1)))
        self.relu = nn.LeakyReLU()
        self.output_layer1 = nn.Linear(int(np.sqrt(self.mlp_dim1)), 1)
        self.dropout = nn.Dropout(p=self.dropout_rate)
        if self.use_alpha:
            mlp_input_size += self.encoding_dim
            if self.use_vj:
                mlp_input_size += 2 * self.cat_embedding_dim
            self.mlp_dim2 = mlp_input_size
            self.hidden_layer2 = nn.Linear(self.mlp_dim2, int(np.sqrt(self.mlp_dim2)))
            self.output_layer2 = nn.Linear(int(np.sqrt(self.mlp_dim2)), 1)

    def forward(self, tcr_batch, pep_batch, cat_batch, t_type_batch):
        pep_encoding = self.pep_encoder(*pep_batch)
        tcra, tcrb = tcr_batch
        tcrb_encoding = self.tcrb_encoder(*tcrb)
        va, vb, ja, jb, mhc = cat_batch
        t_type = t_type_batch.view(len(t_type_batch), 1)
        mlp_input = [tcrb_encoding, pep_encoding]
        if self.use_vj:
            va, vb = self.v_embedding(va), self.v_embedding(vb)
            ja, jb = self.j_embedding(ja), self.j_embedding(jb)
            mlp_input += [vb, jb]
        if self.use_mhc:
            mlp_input += [self.mhc_embedding(mhc)]
        if self.use_t_type:
            mlp_input += [t_type]
        if tcra:
            mlp_input += [self.tcra_encoder(*tcra)]
            if self.use_vj:
                mlp_input += [va, ja]
            h = self.dropout(self.relu(self.hidden_layer2(torch.cat(mlp_input, 1))))
            out = self.output_layer2(h)
        else:
            h = self.dropout(self.relu(self.hidden_layer1(torch.cat(mlp_input, 1))))
            out = self.output_layer1(h)
        return torch.sigmoid(out)

    def step(self, batch):
        """Verbatim from ERGOLightning.step: routes pairs with and without a
        TCRa to the two heads and stitches the predictions back together."""
        if not batch:
            return None
        tcra, tcrb, pep, va, vb, ja, jb, mhc, t_type, sign, weight = batch
        if self.tcr_encoding_model == "LSTM":
            len_b = torch.sum((tcrb > 0).int(), dim=1)
            len_a = torch.sum((tcra > 0).int(), dim=1)
        else:
            len_a = torch.sum(tcra, dim=[1, 2]) - 1
        len_p = torch.sum((pep > 0).int(), dim=1)
        if self.use_alpha:
            missing = (len_a == 0).nonzero(as_tuple=True)
            full = len_a.nonzero(as_tuple=True)
            if self.tcr_encoding_model == "LSTM":
                a_ful, b_ful, b_mis = ((tcra[full], len_a[full]), (tcrb[full], len_b[full]),
                                       (tcrb[missing], len_b[missing]))
            else:
                a_ful, b_ful, b_mis = (tcra[full],), (tcrb[full],), (tcrb[missing],)
            y_hat = torch.zeros(len(sign)).to(len_a.device)
            for sel, tb in ((missing, (None, b_mis)), (full, ((a_ful), b_ful))):
                if not len(sel[0]):
                    continue
                cat = (va[sel], vb[sel], ja[sel], jb[sel], mhc[sel])
                y_hat[sel] = self.forward(tb, (pep[sel], len_p[sel]), cat,
                                          t_type[sel]).squeeze(-1)
        else:
            tb = (None, (tcrb, len_b) if self.tcr_encoding_model == "LSTM" else (tcrb,))
            y_hat = self.forward(tb, (pep, len_p), (va, vb, ja, jb, mhc), t_type).squeeze(-1)
        return sign, y_hat, weight


# ----------------------------------------------------------------- data

def to_samples(df):
    """Our benchmark rows in ERGO-II's sample-dict format. Their own pickles use
    'TRAV22*01' and 'HLA-B*07:02', which is exactly how our table stores them,
    so no renaming is needed."""
    out = []
    for r in df.itertuples(index=False):
        out.append({"tcra": r.cdr3a if isinstance(r.cdr3a, str) and r.cdr3a else "UNK",
                    "tcrb": r.cdr3b, "va": r.va, "ja": r.ja, "vb": r.vb, "jb": r.jb,
                    "t_cell_type": "MHCI", "peptide": r.peptide, "mhc": r.hla,
                    "sign": int(r.label)})
    return out


def loader(samples, dicts, bs, shuffle):
    ds = SignedPairsDataset(samples, dicts)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=4,
                      collate_fn=lambda b: ds.collate(b, tcr_encoding=HP["tcr_encoding_model"],
                                                      cat_encoding=HP["cat_encoding"]))


def predict(model, samples, dicts, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader(samples, dicts, bs, False):
            if batch is None:
                continue
            batch = [t.to(DEV) for t in batch]
            _, y_hat, _ = model.step(batch)
            out.append(y_hat.detach().cpu().numpy().reshape(-1))
    return np.concatenate(out)


def lev(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def distance_buckets(te, scores, train_peps, extra, auc01):
    from sklearn.metrics import roc_auc_score
    dist = {p: min(lev(p, q) for q in train_peps) for p in te.peptide.unique()}
    extra["min_edit_distance_per_peptide"] = {k: int(v) for k, v in dist.items()}
    dd = te.assign(score=scores, dist=te.peptide.map(dist))
    for tag, sel in (("d0", lambda v: v == 0), ("d1", lambda v: v == 1),
                     ("d2plus", lambda v: v >= 2), ("d4plus_challenge", lambda v: v >= 4)):
        peps = [k for k, v in dist.items() if sel(v)]
        per, per01 = [], []
        for _, g in dd[dd.peptide.isin(peps)].groupby("peptide"):
            if g.label.nunique() > 1 and g.label.sum() >= 5:
                per.append(roc_auc_score(g.label, g.score))
                per01.append(auc01(g.label.to_numpy(), g.score.to_numpy()))
        extra[f"macro_auroc_{tag}"] = float(np.nanmean(per)) if per else float("nan")
        extra[f"macro_auc01_{tag}"] = float(np.nanmean(per01)) if per01 else float("nan")
        extra[f"n_peptides_{tag}"] = len(per)
        s = (f"macro_auroc={extra[f'macro_auroc_{tag}']:.4f}  "
             f"macro_auc01={extra[f'macro_auc01_{tag}']:.4f}") if per else "no peptides"
        print(f"        edit {tag:17s} peptides={len(per):2d}  {s}", flush=True)


# ----------------------------------------------------------------- runs

def released(name, version, te, te_samples):
    from common import evaluate, auc01
    train_pickle = f"{EG}/Samples/{'vdjdb' if version == '1veajht' else 'mcpas'}_train_samples.pickle"
    train = pickle.load(open(train_pickle, "rb"))
    dicts = get_index_dicts(train)
    vatox, vbtox, jatox, jbtox, mhctox = dicts
    model = ERGOCore(HP, len(vatox) + len(vbtox), len(jatox) + len(jbtox), len(mhctox))

    ck = f"{EG}/Models/version_{version}/checkpoints"
    ck = os.path.join(ck, sorted(os.listdir(ck))[0])
    sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[{name}] loaded {os.path.basename(ck)}; missing={list(missing)} "
          f"unexpected={list(unexpected)}")
    assert not missing and not unexpected, "architecture drifted from the release"
    model.to(DEV)

    p = predict(model, te_samples, dicts)
    print(f"[{name}] scores min {p.min():.4f} max {p.max():.4f} mean {p.mean():.4f}")
    extra = {"checkpoint": os.path.basename(ck), "train_pickle": os.path.basename(train_pickle),
             "n_train_pairs_authors": len(train)}
    distance_buckets(te, p, set(s["peptide"] for s in train), extra, auc01)
    evaluate(te, p, name,
             notes=f"ERGO-II as released by the authors ({version}: AE encoder, alpha+V/J+MHC"
                   f"+T-type), trained by them on {os.path.basename(train_pickle)} "
                   f"({len(train)} pairs) and scored here with their own Loader/collate. "
                   "Leakage-controlled: read macro_auroc_d0/_d1/_d2plus, not macro_auroc.",
             extra=extra)
    return p


def retrain(tr, va_df, te, te_samples, epochs=8, bs=512):
    from common import evaluate, auc01
    from sklearn.metrics import roc_auc_score

    tr_s, va_s = to_samples(tr), to_samples(va_df)
    dicts = get_index_dicts(tr_s)
    vatox, vbtox, jatox, jbtox, mhctox = dicts
    print(f"[M16] vocab  V={len(vatox)+len(vbtox)}  J={len(jatox)+len(jbtox)}  "
          f"MHC={len(mhctox)}")
    model = ERGOCore(HP, len(vatox) + len(vbtox), len(jatox) + len(jbtox),
                     len(mhctox)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])

    best, best_state, best_ep = -1.0, None, -1
    tl = loader(tr_s, dicts, bs, True)
    for ep in range(epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for batch in tl:
            if batch is None:
                continue
            batch = [t.to(DEV) for t in batch]
            y, y_hat, w = model.step(batch)
            loss = F.binary_cross_entropy(y_hat.clamp(1e-7, 1 - 1e-7), y, weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        pv = predict(model, va_s, dicts)
        vauc = roc_auc_score(va_df.label.to_numpy(), pv)
        print(f"[M16] epoch {ep+1}/{epochs}  loss {tot/max(nb,1):.4f}  "
              f"val_auroc(seen peptides) {vauc:.4f}  {time.time()-t0:.0f}s", flush=True)
        if vauc > best:
            best, best_ep = vauc, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"[M16] best val AUROC {best:.4f} at epoch {best_ep}")

    p = predict(model, te_samples, dicts)
    extra = {"val_auroc_seen_peptides": float(best), "best_epoch": best_ep,
             "epochs": epochs, "n_train_pairs": len(tr_s), "n_val_pairs": len(va_s)}
    distance_buckets(te, p, set(tr.peptide.unique()), extra, auc01)
    evaluate(te, p, "M16_ergo2_retrained",
             notes="ERGO-II architecture exactly as published (AE CDR3 encoders, peptide "
                   "LSTM, learned V/J/MHC/T-type embeddings, two MLP heads), retrained by us "
                   "on our epitope-disjoint split with the authors' own hyperparameters "
                   "(lr 1e-3, wd 1e-5, dropout 0.1, batch 512). Model selection on a "
                   "seen-peptide validation fold. Every test peptide is >=5 edits from every "
                   "training peptide, so this is the clean counterpart to M16r.",
             extra=extra)
    return p


def main():
    from common import seen_val_split
    b = pd.read_csv(BENCH)
    tr_all, te = b[b.split == "train"].copy(), b[b.split == "test"].copy()
    fit_mask, val_mask = seen_val_split(tr_all, frac=0.12, seed=0)   # boolean masks
    tr, va_df = tr_all[fit_mask].copy(), tr_all[val_mask].copy()
    print(f"[m16] train {len(tr)}  val {len(va_df)}  test {len(te)}")
    te_samples = to_samples(te)

    released("M16r_ergo2_released_vdjdb", "1veajht", te, te_samples)
    released("M16r_ergo2_released_mcpas", "1meajht", te, te_samples)
    retrain(tr, va_df, te, te_samples)


if __name__ == "__main__":
    main()
