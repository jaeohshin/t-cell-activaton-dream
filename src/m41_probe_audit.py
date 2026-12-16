"""Stage 2 probe audit (docs/08 §8.8): mechanical pass/fail for the three engines.

Checks only that the pipeline ran — per-engine failed complexes, output counts,
and that every probe pair produced the confidence file its feature extractor
needs. Computes no AUROC and reads no labels: the probe rows come from sealed
peptides, so scoring them here would break the seal.

Run with the syntax outputs already rsynced to data/immrep25/probe100/.
"""
import argparse
import glob
import json
import os

import pandas as pd

ROOT = "/data/work/dream"
P = f"{ROOT}/data/immrep25/probe100"
OUT = f"{ROOT}/results/M41_probe100_audit.json"
PASS_MAX_FAIL = 0.05  # docs/08 §8.8


def check_boltz(ids):
    """Local Boltz-2: out/boltz_results_yaml/predictions/<id>/ with pae + confidence."""
    base = None
    for cand in glob.glob(f"{P}/out/*/predictions"):
        base = cand
        break
    if base is None:
        return {"found": False, "note": "no out/*/predictions directory"}
    ok, missing_conf, missing_pae = [], [], []
    for i in ids:
        d = f"{base}/{i}"
        if not os.path.isdir(d):
            continue
        conf = glob.glob(f"{d}/confidence_{i}_model_*.json")
        pae = glob.glob(f"{d}/pae_{i}_model_*.npz")
        if not conf:
            missing_conf.append(i)
        elif not pae:
            missing_pae.append(i)
        else:
            ok.append(i)
    return {
        "found": True,
        "dir": base,
        "complete": len(ok),
        "missing_confidence": len(missing_conf),
        "missing_pae": len(missing_pae),
        "examples_missing": (missing_conf + missing_pae)[:5],
    }


def check_af3(ids):
    ok, bad = [], []
    for i in ids:
        hits = glob.glob(f"{P}/af3_out/{i.lower()}/*summary_confidences.json") or glob.glob(
            f"{P}/af3_out/{i}/*summary_confidences.json"
        )
        (ok if hits else bad).append(i)
    return {"complete": len(ok), "missing": len(bad), "examples_missing": bad[:5]}


def check_pt2(ids):
    ok, bad = [], []
    for i in ids:
        hits = glob.glob(f"{P}/pt2_out/**/{i}/**/*summary_confidence*.json", recursive=True)
        (ok if hits else bad).append(i)
    return {"complete": len(ok), "missing": len(bad), "examples_missing": bad[:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="boltz,af3,pt2")
    args = ap.parse_args()

    probe = pd.read_csv(f"{P}/probe100.csv")
    ids = probe.pair_id.tolist()
    n = len(ids)

    rep = {"n_probe_rows": n, "pass_threshold_failed_fraction": PASS_MAX_FAIL, "engines": {}}
    fns = {"boltz": check_boltz, "af3": check_af3, "pt2": check_pt2}
    for e in args.engines.split(","):
        r = fns[e](ids)
        done = r.get("complete", 0)
        r["failed_fraction"] = round((n - done) / n, 4)
        r["verdict"] = "PASS" if (n - done) / n <= PASS_MAX_FAIL else "FAIL"
        rep["engines"][e] = r

    verdicts = [v["verdict"] for v in rep["engines"].values()]
    rep["overall"] = "STAGE2_PASS" if all(v == "PASS" for v in verdicts) else "STAGE2_FAIL"

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=2)
    print(json.dumps(rep, indent=2))
    print()
    print(rep["overall"])


if __name__ == "__main__":
    main()
