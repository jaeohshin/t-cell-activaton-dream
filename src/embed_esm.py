"""Cache mean-pooled ESM-2 embeddings for every unique sequence in the benchmark."""
import sys, os, json, time
sys.path.insert(0, "/data/work/dream/src")
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from common import load_data, PROC

MODEL = os.environ.get("ESM_MODEL", "facebook/esm2_t33_650M_UR50D")
TAG = MODEL.split("/")[-1]
OUTDIR = f"{PROC}/emb_{TAG}"


def main():
    tr, te = load_data()
    import pandas as pd
    both = pd.concat([tr, te], ignore_index=True)
    seqs = set()
    for c in ["cdr3a", "cdr3b", "peptide", "hla_pseudo"]:
        seqs |= set(x for x in both[c].fillna("") if x)
    seqs = sorted(seqs)
    print(f"[esm] {len(seqs)} unique sequences -> {MODEL}", flush=True)

    os.makedirs(OUTDIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()

    # sort by length to keep batches tight
    seqs.sort(key=len)
    embs, bs, t0 = [], 256, time.time()
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            chunk = seqs[i:i + bs]
            enc = tok(chunk, return_tensors="pt", padding=True).to("cuda")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            # drop BOS/EOS from the mean
            mask[:, 0] = 0
            idx = enc["attention_mask"].sum(1) - 1
            mask[torch.arange(len(chunk)), idx] = 0
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(pooled.float().cpu().numpy())
            if i % (bs * 50) == 0:
                print(f"  {i}/{len(seqs)}  {time.time()-t0:.0f}s", flush=True)
    E = np.concatenate(embs).astype(np.float32)
    np.save(f"{OUTDIR}/emb.npy", E)
    json.dump({s: i for i, s in enumerate(seqs)}, open(f"{OUTDIR}/index.json", "w"))
    print(f"[esm] wrote {E.shape} in {time.time()-t0:.0f}s -> {OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
