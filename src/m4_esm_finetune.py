"""
M4  Fine-tuned ESM-2 35M cross-encoder.

The four sequences are concatenated into one string with '--' separators, so
self-attention can relate every CDR3 residue to every peptide residue from
layer 1 -- the thing a late-fusion concat-MLP (M3) structurally cannot do.
"""
import sys, time, os
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import roc_auc_score
from common import load_data, evaluate, seen_val_split, quick_metrics

MODEL = "facebook/esm2_t12_35M_UR50D"
MAXLEN = 96
EPOCHS = int(os.environ.get("EPOCHS", 3))


def join(r):
    return f"{r['cdr3a']}--{r['cdr3b']}--{r['peptide']}--{r['hla_pseudo']}"


class DS(Dataset):
    def __init__(self, df, tok):
        self.txt = [join(r) for _, r in df[["cdr3a", "cdr3b", "peptide", "hla_pseudo"]].iterrows()]
        self.y = df.label.to_numpy().astype(np.float32)
        self.tok = tok

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.txt[i], self.y[i]


def collate(batch, tok):
    txt, y = zip(*batch)
    enc = tok(list(txt), return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
    return enc, torch.tensor(y)


class CrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.esm = AutoModel.from_pretrained(MODEL)
        d = self.esm.config.hidden_size
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, enc):
        out = self.esm(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def run():
    tr, te = load_data()
    fitm, valm = seen_val_split(tr)
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = "cuda"
    model = CrossEncoder().to(dev)

    fit, val = tr[fitm].reset_index(drop=True), tr[valm].reset_index(drop=True)
    cf = lambda b: collate(b, tok)
    dl_fit = DataLoader(DS(fit, tok), batch_size=256, shuffle=True, collate_fn=cf,
                        num_workers=4, drop_last=True)
    dl_val = DataLoader(DS(val, tok), batch_size=512, collate_fn=cf, num_workers=4)
    dl_te = DataLoader(DS(te, tok), batch_size=512, collate_fn=cf, num_workers=4)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = EPOCHS * len(dl_fit)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-5, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    lossf = nn.BCEWithLogitsLoss()
    t0 = time.time()

    def predict(dl):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for enc, _ in dl:
                enc = {k: v.to(dev) for k, v in enc.items()}
                out.append(torch.sigmoid(model(enc).float()).cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1, None
    for ep in range(EPOCHS):
        model.train()
        tot = n = 0
        for i, (enc, y) in enumerate(dl_fit):
            enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(enc).float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item() * len(y); n += len(y)
            if i % 300 == 0:
                print(f"  ep{ep} step{i}/{len(dl_fit)} loss={tot/max(n,1):.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        vs = predict(dl_val)
        va = roc_auc_score(val.label, vs)
        print(f"  ep{ep} done seen-val auc={va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if va > best:
            best, best_state = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.to(dev)

    seen = quick_metrics(val, predict(dl_val))
    s = predict(dl_te)
    evaluate(te, s, "M4_esm_finetune",
             f"Fine-tuned {MODEL} cross-encoder on 'cdr3a--cdr3b--peptide--hlapseudo', "
             f"{EPOCHS} epochs, {time.time()-t0:.0f}s", extra=seen)


if __name__ == "__main__":
    run()
