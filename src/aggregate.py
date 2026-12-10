"""Collect every model's metrics into one table."""
import glob, json, os
import pandas as pd

RESULTS = "/data/work/dream/results"
ORDER = ["M1_peptide_only", "M2_kmer_lgbm", "M3_esm_frozen", "M4_esm_finetune",
         "M5a_tulip_pretrained", "M5b_tulip_retrained", "M6_retrieval",
         "M7_contrastive", "M8_interaction_cnn", "M10_nettcr_style",
         "M9_negdesign_all", "M9_negdesign_within", "M9_negdesign_across",
         "M9_negdesign_balanced"]

rows = []
for f in sorted(glob.glob(f"{RESULTS}/*_metrics.json")):
    rows.append(json.load(open(f)))
df = pd.DataFrame(rows)
df["_o"] = df.model.apply(lambda m: ORDER.index(m) if m in ORDER else 99)
df = df.sort_values("_o").drop(columns="_o")

cols = ["model", "seen_macro_auroc", "macro_auroc", "macro_auc01", "auroc_all",
        "auroc_within", "auroc_across", "shortcut_gap", "n_eval_peptides", "notes"]
cols = [c for c in cols if c in df.columns]
df[cols].to_csv(f"{RESULTS}/SUMMARY.csv", index=False)

show = df[[c for c in cols if c != "notes"]].copy()
for c in show.columns[1:]:
    if show[c].dtype.kind == "f":
        show[c] = show[c].round(3)
print(show.to_string(index=False))
print(f"\nwrote {RESULTS}/SUMMARY.csv")
