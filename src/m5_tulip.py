"""
M5  TULIP-TCR -- a published model built specifically for unseen peptides.

Two settings, because the obvious one is not honest on its own:
  (a) pretrained : the authors' released weights, scored zero-shot. TULIP was
      trained on VDJdb/IEDB/McPAS, so our 'unseen' test epitopes (GILGFVFTL,
      NLVPMVATV, ...) are almost certainly in its training set. Reported as an
      optimistic ceiling, not as a generalisation result.
  (b) retrained  : same architecture trained from scratch on our train split
      only, so its test epitopes really are unseen. This is the comparable number.

TULIP scores a pair by the log-likelihood the decoder assigns to the peptide
given the TCR -- a generative, not discriminative, criterion.
"""
import sys, os, json, time, argparse
sys.path.insert(0, "/data/work/dream/src")
TULIP = "/data/work/dream/external/TULIP-TCR"
sys.path.insert(0, TULIP)
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, BertConfig, BertModel
from tokenizers.processors import TemplateProcessing
from common import load_data, evaluate, seen_val_split, quick_metrics, PROC
from src.multiTrans import (TulipPetal, TCRDataset, BertLastPooler, Tulip,
                            get_logscore, train_unsupervised, MyMasking)

MHC_FALLBACK = "HLA class I"


def to_tulip(df, path, mhc_vocab):
    out = pd.DataFrame({
        "CDR3b": df.cdr3b.fillna("<MIS>").replace("", "<MIS>"),
        "CDR3a": df.cdr3a.fillna("<MIS>").replace("", "<MIS>"),
        "peptide": df.peptide,
        "MHC": [h if h in mhc_vocab else MHC_FALLBACK for h in df.hla],
        "binder": df.label,
    })
    out.to_csv(path, index=False)
    return out


def build_tokenizers():
    tok = AutoTokenizer.from_pretrained(f"{TULIP}/aatok/")
    for t, v in [("pad_token", "<PAD>"), ("sep_token", "<MIS>"), ("cls_token", "<CLS>"),
                 ("eos_token", "<EOS>"), ("mask_token", "<MASK>")]:
        if getattr(tok, t) is None:
            tok.add_special_tokens({t: v})
    tok._tokenizer.post_processor = TemplateProcessing(
        single="<CLS> $A <EOS>", pair="<CLS> $A <MIS> $B:1 <EOS>:1",
        special_tokens=[("<EOS>", 2), ("<CLS>", 3), ("<MIS>", 4)])
    mhctok = AutoTokenizer.from_pretrained(f"{TULIP}/mhctok/")
    return tok, mhctok


def build_model(tok, mhctok, cfg):
    vocab = len(tok._tokenizer.get_vocab())
    mhcvocab = len(mhctok._tokenizer.get_vocab())
    enc = BertConfig(vocab_size=vocab, max_position_embeddings=50,
                     num_attention_heads=cfg["num_attn_heads"],
                     num_hidden_layers=cfg["num_hidden_layers"],
                     hidden_size=cfg["hidden_size"], type_vocab_size=1,
                     pad_token_id=tok.pad_token_id)
    enc.mhc_vocab_size = mhcvocab
    dec = BertConfig(vocab_size=vocab, max_position_embeddings=50,
                     num_attention_heads=cfg["num_attn_heads"],
                     num_hidden_layers=cfg["num_hidden_layers"],
                     hidden_size=cfg["hidden_size"], type_vocab_size=1,
                     is_decoder=True, pad_token_id=tok.pad_token_id)
    dec.add_cross_attention = True
    ds = []
    for _ in range(3):
        d = TulipPetal(config=dec); d.pooler = BertLastPooler(config=dec); ds.append(d)
    return Tulip(encoderA=BertModel(config=enc), encoderB=BertModel(config=enc),
                 encoderE=BertModel(config=enc), decoderA=ds[0], decoderB=ds[1], decoderE=ds[2])


def score_all(csv_path, model, tok, mhctok, dev, peptides):
    """Returns a score per row of csv_path, in file order."""
    df = pd.read_csv(csv_path)
    scores = np.full(len(df), np.nan)
    for pep in peptides:
        ds = TCRDataset(csv_path, tok, dev, target_peptide=[pep], mhctok=mhctok)
        if len(ds) == 0:
            continue
        s = -1 * np.array(get_logscore(ds, model, ignore_index=tok.pad_token_id))
        scores[ds.df.index.to_numpy()] = s
        print(f"    scored {pep}: {len(ds)} rows", flush=True)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrained", "retrained"], default="pretrained")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--config", default=f"{TULIP}/configs/shallow.config.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cuda")
    tok, mhctok = build_tokenizers()
    mhc_vocab = set(json.load(open(f"{TULIP}/mhctok/tokenizer.json"))["model"]["vocab"])
    cfg = json.load(open(args.config))

    tr, te = load_data()
    work = f"{PROC}/tulip"; os.makedirs(work, exist_ok=True)
    te_csv = f"{work}/test.csv"; to_tulip(te, te_csv, mhc_vocab)
    fitm, valm = seen_val_split(tr)
    fit_csv = f"{work}/fit.csv"; to_tulip(tr[fitm], fit_csv, mhc_vocab)
    val_csv = f"{work}/val.csv"; to_tulip(tr[valm], val_csv, mhc_vocab)

    model = build_model(tok, mhctok, cfg)
    t0 = time.time()

    if args.mode == "pretrained":
        sd = torch.load(f"{TULIP}/model_weights/pytorch_model.bin", map_location="cpu")
        model.load_state_dict(sd)
        model.to(dev)
        name = "M5a_tulip_pretrained"
        notes = ("TULIP-TCR released weights, zero-shot. LEAKAGE: TULIP was pretrained on "
                 "VDJdb/IEDB/McPAS, which contain our test epitopes. Optimistic ceiling only.")
        seen = {}
    else:
        model.to(dev)
        train_ds = TCRDataset(fit_csv, tok, dev, mhctok=mhctok)
        val_ds = TCRDataset(val_csv, tok, dev, mhctok=mhctok)
        dl = torch.utils.data.DataLoader(dataset=train_ds, batch_size=256, shuffle=True,
                                         collate_fn=train_ds.all2allmhc_collate_function)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        criterion = torch.nn.NLLLoss(ignore_index=tok.pad_token_id, reduction="sum")
        masker = MyMasking(tok, mlm_probability=0.15)
        for ep in range(args.epochs):
            losses = train_unsupervised(model, opt, masker, dl, criterion)
            print(f"  [tulip] epoch {ep} losses={[round(float(x), 2) for x in losses]} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        name = "M5b_tulip_retrained"
        notes = (f"TULIP-TCR architecture ({cfg}) trained from scratch on our train split only "
                 f"({args.epochs} epochs). Test epitopes genuinely unseen.")
        sv = score_all(val_csv, model, tok, mhctok, dev, pd.read_csv(val_csv).peptide.unique())
        seen = quick_metrics(tr[valm].reset_index(drop=True), np.nan_to_num(sv, nan=np.nanmin(sv)))

    peps = te.peptide.unique()
    s = score_all(te_csv, model, tok, mhctok, dev, peps)
    s = np.nan_to_num(s, nan=float(np.nanmin(s)))
    evaluate(te, s, name, notes + f" | {time.time()-t0:.0f}s", extra=seen)


if __name__ == "__main__":
    main()
