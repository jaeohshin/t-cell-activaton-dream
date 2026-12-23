"""
M28 -- Improvement #2: GPU-Batched Shear-Force Catch-Bond Pulling Simulation
across all 4,996 x 5-seed Boltz-2 TCR-pMHC complexes on RTX 4090.

For each complex structure:
  1. Build elastic spring network (intramolecular TCR fold, MHC groove anchor,
     peptide-MHC seating, and breakable Bell/Gaussian-rupture TCR-pMHC interface bonds
     weighted by heavy-atom H-bond/salt-bridge/vdW contact density).
  2. Run 3 steered overdamped force-ramp pulling trajectories in batched PyTorch on GPU:
     - Forward shear (along peptide N->C + 0.30 membrane-normal)
     - Reverse shear (along peptide C->N + 0.30 membrane-normal)
     - Pure normal peeling (along membrane-normal)
  3. Extract mechanical rupture force, contact survival at mid/high load,
     shear-engaged new contacts (steric catching against peptide bulge),
     peel-to-shear lift ratio, mechanical work to rupture, and catch anisotropy ratio.

Writes data/processed/shear_catchbond_5k.csv keyed by complex_id.
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

# CSV float precision.  pandas' default writes the full float64
# round-trip repr (up to 17 significant digits); these features come
# from 5-seed structure predictions whose seed-to-seed spread is in
# the third decimal, so the extra digits are float noise, not signal.
# 6 significant digits: no order reversals, max relative error 5e-6.
FLOAT_FMT = "%.6g"

ROOT = "/data/work/dream"
PRED = f"{ROOT}/data/structures/cplx_5k/predictions"
IDX = f"{ROOT}/data/structures/cplx_5k/index.csv"
OUT = f"{ROOT}/data/processed/shear_catchbond_5k.csv"

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
POLAR_AA = {"R", "K", "H", "D", "E", "N", "Q", "S", "T", "Y", "W"}
MAX_N = 450


def _parse_one_pdb(path, a0, a1, b0, b1):
    """Extract CA coords, chain tags (0:A,1:B,2:M,3:P), cdr3 mask, and per-pair bond weights."""
    order = []
    res = {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            aname = ln[12:16].strip()
            elem = (ln[76:78].strip() or aname[:1]).upper()
            if elem == "H":
                continue
            rn = ln[17:20].strip()
            aa1 = THREE2ONE.get(rn)
            if aa1 is None:
                continue
            ch = ln[21]
            if ch not in ("A", "B", "M", "P"):
                continue
            key = (ch, int(ln[22:26]))
            if key not in res:
                res[key] = [aa1, None, [], []]
                order.append(key)
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            res[key][2].append(xyz)
            res[key][3].append(elem in ("N", "O"))
            if aname == "CA":
                res[key][1] = xyz

    by_ch = {"A": [], "B": [], "M": [], "P": []}
    for k in order:
        aa1, ca, pts, pol = res[k]
        arr = np.asarray(pts, dtype=np.float32)
        if ca is None:
            ca = arr.mean(0)
        by_ch[k[0]].append((np.asarray(ca, dtype=np.float32), arr, np.asarray(pol, dtype=bool)))

    la, lb, lm, lp = len(by_ch["A"]), len(by_ch["B"]), len(by_ch["M"]), len(by_ch["P"])
    n = la + lb + lm + lp
    if min(la, lb, lm, lp) == 0 or n > MAX_N:
        return None
    cdr3_a = list(range(a0, a1))
    cdr3_b = list(range(la + b0, la + b1))
    if not cdr3_a or not cdr3_b:
        return None

    ca_all = np.vstack([np.stack([x[0] for x in by_ch[c]]) for c in ("A", "B", "M", "P")])
    chain_id = np.concatenate([
        np.zeros(la, dtype=np.int8),
        np.ones(lb, dtype=np.int8),
        np.full(lm, 2, dtype=np.int8),
        np.full(lp, 3, dtype=np.int8),
    ])
    is_cdr3 = np.zeros(n, dtype=bool)
    is_cdr3[cdr3_a] = True
    is_cdr3[cdr3_b] = True

    # Compute heavy-atom interface contact bonus between TCR (A+B) and P
    tcr_list = by_ch["A"] + by_ch["B"]
    pep_list = by_ch["P"]
    t_off_p = la + lb + lm
    bond_bonus = np.zeros((la + lb, lp), dtype=np.float32)
    for i, (_, xt, pt) in enumerate(tcr_list):
        c_t = xt.mean(0)
        for j, (_, xp, pp) in enumerate(pep_list):
            if np.linalg.norm(c_t - xp.mean(0)) > 18.0:
                continue
            dmat = np.sqrt(((xt[:, None, :] - xp[None, :, :]) ** 2).sum(-1))
            md = float(dmat.min())
            if md <= 5.5:
                w = 1.0
                if md <= 3.6 and pt.any() and pp.any():
                    d_pol = dmat[np.ix_(pt, pp)].min()
                    if d_pol <= 3.5:
                        w = 2.2  # H-bond / polar lock bonus
                bond_bonus[i, j] = w

    return ca_all, chain_id, is_cdr3, bond_bonus


def _prep_complex(args):
    cid, a0, a1, b0, b1, pred_dir = args
    pdbs = sorted(glob.glob(f"{pred_dir}/{cid}/{cid}_model_*.pdb"))
    out = []
    for p in pdbs:
        k = int(p.rsplit("_model_", 1)[1].split(".")[0])
        res = _parse_one_pdb(p, a0, a1, b0, b1)
        if res is not None:
            out.append((k, res))
    if not out:
        return None
    out.sort(key=lambda x: x[0])
    return cid, [x[1] for x in out]


@torch.no_grad()
def simulate_batch(items, device, pull_mode="fwd", n_steps=100, f_atom_max=11.5):
    """
    Simulate overdamped steered pulling on a batch of B structures simultaneously on GPU.
    items: list of (ca_all, chain_id, is_cdr3, bond_bonus)
    pull_mode: 'fwd' (+0.9 shear + 0.3 norm), 'rev' (-0.9 shear + 0.3 norm), 'norm' (+1.0 norm)
    """
    B = len(items)
    x0 = torch.zeros((B, MAX_N, 3), device=device, dtype=torch.float32)
    valid_mask = torch.zeros((B, MAX_N), device=device, dtype=torch.bool)
    tcr_mask = torch.zeros((B, MAX_N), device=device, dtype=torch.bool)
    tcr_pull_mask = torch.zeros((B, MAX_N), device=device, dtype=torch.bool)
    mhc_mask = torch.zeros((B, MAX_N), device=device, dtype=torch.bool)
    pep_mask = torch.zeros((B, MAX_N), device=device, dtype=torch.bool)
    cdr3_mask = torch.zeros((B, MAX_N), device=device, dtype=torch.bool)
    bonus_full = torch.zeros((B, MAX_N, MAX_N), device=device, dtype=torch.float32)

    e_pull = torch.zeros((B, 3), device=device, dtype=torch.float32)
    e_shear = torch.zeros((B, 3), device=device, dtype=torch.float32)
    e_norm = torch.zeros((B, 3), device=device, dtype=torch.float32)

    for bi, (ca, ch, c3, bbon) in enumerate(items):
        n = len(ca)
        x0[bi, :n] = torch.from_numpy(ca).to(device)
        valid_mask[bi, :n] = True
        ch_t = torch.from_numpy(ch).to(device)
        tcr_m = (ch_t == 0) | (ch_t == 1)
        mhc_m = ch_t == 2
        pep_m = ch_t == 3
        c3_t = torch.from_numpy(c3).to(device)

        tcr_mask[bi, :n] = tcr_m
        tcr_pull_mask[bi, :n] = tcr_m & (~c3_t)  # pull on TCR V-domain scaffold so CDR3 is free to flex/catch
        mhc_mask[bi, :n] = mhc_m
        pep_mask[bi, :n] = pep_m
        cdr3_mask[bi, :n] = c3_t

        ltcr = int(tcr_m.sum())
        lp = int(pep_m.sum())
        p_off = n - lp
        bb_t = torch.from_numpy(bbon).to(device)
        bonus_full[bi, :ltcr, p_off:n] = bb_t
        bonus_full[bi, p_off:n, :ltcr] = bb_t.T

        ca_p = ca[ch == 3]
        ca_m = ca[ch == 2]
        ca_c3 = ca[c3]
        sh = ca_p[-1] - ca_p[0]
        sh = sh / max(np.linalg.norm(sh), 1e-6)
        nm = ca_c3.mean(0) - ca_m.mean(0)
        nm = nm - np.dot(nm, sh) * sh
        nm = nm / max(np.linalg.norm(nm), 1e-6)

        e_shear[bi] = torch.from_numpy(sh).to(device)
        e_norm[bi] = torch.from_numpy(nm).to(device)
        if pull_mode == "fwd":
            vec = 0.90 * sh + 0.30 * nm
        elif pull_mode == "rev":
            vec = -0.90 * sh + 0.30 * nm
        else:
            vec = nm
        vec = vec / max(np.linalg.norm(vec), 1e-6)
        e_pull[bi] = torch.from_numpy(vec).to(device)

    # Initial pairwise distance matrix & spring topology
    diff0 = x0[:, :, None, :] - x0[:, None, :, :]
    d0 = torch.sqrt((diff0 ** 2).sum(-1) + 1e-8)
    pair_valid = valid_mask[:, :, None] & valid_mask[:, None, :]
    not_self = ~torch.eye(MAX_N, device=device, dtype=torch.bool)[None, :, :]
    pair_valid = pair_valid & not_self

    # Group masks
    same_tcr = tcr_mask[:, :, None] & tcr_mask[:, None, :]
    same_pmhc = (mhc_mask | pep_mask)[:, :, None] & (mhc_mask | pep_mask)[:, None, :]
    inter_tcr_pmhc = (tcr_mask[:, :, None] & (mhc_mask | pep_mask)[:, None, :]) | ((mhc_mask | pep_mask)[:, :, None] & tcr_mask[:, None, :])
    inter_tcr_pep = tcr_mask[:, :, None] & pep_mask[:, None, :]
    inter_cdr3_pep = cdr3_mask[:, :, None] & pep_mask[:, None, :]

    # Intra-domain springs (stiff fold, numerically stable for dt=0.02)
    intra_mask = (same_tcr | same_pmhc) & (d0 <= 11.0) & pair_valid
    k_intra = 1.5 * intra_mask.float()

    # Breakable TCR-pMHC bonds: specific TCR-P bonds weighted by H-bond/contact bonus; weak TCR-M scaffold background
    inter_tcr_mhc = (tcr_mask[:, :, None] & mhc_mask[:, None, :]) | (mhc_mask[:, :, None] & tcr_mask[:, None, :])
    init_bond = inter_tcr_pmhc & (d0 <= 8.5) & pair_valid
    k_tp = torch.where(inter_tcr_pep | inter_tcr_pep.transpose(1, 2), 0.5 + 0.8 * bonus_full, 0.12)
    k_bond = torch.where(init_bond, k_tp, torch.zeros_like(d0))
    # Track CDR3-P bonds specifically (heavy-atom contact bonus > 0 or CA <= 7.5 A)
    init_c3p = inter_cdr3_pep & ((bonus_full > 0.5) | (d0 <= 7.5)) & pair_valid
    n_init_c3p = init_c3p.sum(dim=(1, 2)).float().clamp(min=1.0)
    # Non-bonded CDR3-P steric catch pairs (initially > 6.0 A, can engage during shear sliding)
    catch_cand = inter_cdr3_pep & (d0 > 6.0) & (d0 <= 14.0) & pair_valid

    # Steric clash floor for ALL TCR-pMHC pairs (prevents TCR passing through peptide bulge!)
    r_steric = torch.minimum(d0, torch.full_like(d0, 5.2))

    x = x0.clone()
    dt = 0.02
    rupt_cut = 1.5  # A stretch before Bell/Gaussian bond rupture

    n_pull_atoms = tcr_pull_mask.sum(dim=1).float().clamp(min=1.0)
    f_rupt50 = torch.full((B,), 1.0, device=device)
    rupt_found = torch.zeros(B, device=device, dtype=torch.bool)
    surv_mid = torch.zeros(B, device=device)
    surv_high = torch.zeros(B, device=device)
    engaged_max = torch.zeros(B, device=device)
    work_acc = torch.zeros(B, device=device)
    peel_lift_mid = torch.zeros(B, device=device)
    pep_strain_mid = torch.zeros(B, device=device)

    mid_step = int(0.55 * n_steps)
    high_step = int(0.85 * n_steps)

    tcr_com0 = (x0 * tcr_mask.unsqueeze(-1).float()).sum(1) / tcr_mask.sum(1, keepdim=True).float().clamp(min=1.0)
    prev_com = tcr_com0.clone()

    for step in range(n_steps):
        frac = (step + 1) / float(n_steps)
        diff = x[:, :, None, :] - x[:, None, :, :]  # x_i - x_j
        d = torch.sqrt((diff ** 2).sum(-1) + 1e-8)
        u = diff / d.unsqueeze(-1)  # unit vector j -> i

        stretch = d - d0
        # 1. Intra-domain harmonic forces
        f_intra = -k_intra * stretch

        # 2. Breakable intermolecular Morse/Gaussian-rupture forces
        ext = torch.clamp(stretch, min=0.0)
        alive_prob = torch.exp(-((ext / rupt_cut) ** 4))
        f_inter_attr = -k_bond * stretch * alive_prob * init_bond.float()

        # 3. Steric repulsion on TCR-pMHC (prevents crossing peptide bulge -> mechanical catching!)
        overlap = torch.clamp(r_steric - d, min=0.0) * inter_tcr_pmhc.float() * pair_valid.float()
        f_steric = 3.5 * overlap

        # Total pairwise scalar force on i along u_ji (positive = push away from j)
        f_mag = f_intra + f_inter_attr + f_steric
        forces = (f_mag.unsqueeze(-1) * u).sum(dim=2)

        # 4. MHC groove harmonic anchor
        forces = forces - 5.0 * (x - x0) * mhc_mask.unsqueeze(-1).float()

        # 5. External steered pulling force on TCR V-domain scaffold
        f_ext_per_atom = f_atom_max * frac
        f_vec = f_ext_per_atom * e_pull[:, None, :] * tcr_pull_mask.unsqueeze(-1).float()
        forces = forces + f_vec

        x = x + dt * torch.clamp(forces, -25.0, 25.0)

        # Track metrics
        com = (x * tcr_mask.unsqueeze(-1).float()).sum(1) / tcr_mask.sum(1, keepdim=True).float().clamp(min=1.0)
        dcom = com - prev_com
        prev_com = com
        work_step = ((f_ext_per_atom * n_pull_atoms) * (dcom * e_pull).sum(-1)).clamp(min=0.0)
        work_acc = work_acc + torch.where(~rupt_found, work_step, torch.zeros_like(work_step))

        # Contact survival fraction (stretch < 1.4 A)
        intact = init_c3p & (stretch < 1.4)
        surv = intact.sum(dim=(1, 2)).float() / n_init_c3p
        newly_rupt = (~rupt_found) & (surv < 0.50)
        f_rupt50 = torch.where(newly_rupt, torch.full_like(f_rupt50, frac), f_rupt50)
        rupt_found = rupt_found | newly_rupt

        # Shear-engaged new CDR3-P contacts (approached <= 5.5 A during slide)
        engaged = (catch_cand & (d <= 5.8)).sum(dim=(1, 2)).float()
        engaged_max = torch.maximum(engaged_max, engaged)

        if step == mid_step:
            surv_mid = surv
            disp_tot = com - tcr_com0
            d_sh = (disp_tot * e_shear).sum(-1).abs().clamp(min=0.05)
            d_nm = (disp_tot * e_norm).sum(-1).clamp(min=0.0)
            peel_lift_mid = d_nm / d_sh
            p_disp = torch.sqrt((((x - x0) ** 2).sum(-1) * pep_mask.float()).sum(1) / pep_mask.sum(1).float().clamp(min=1.0))
            pep_strain_mid = p_disp
        if step == high_step:
            surv_high = surv

    return {
        f"{pull_mode}_f_rupt50": f_rupt50.cpu().numpy(),
        f"{pull_mode}_surv_mid": surv_mid.cpu().numpy(),
        f"{pull_mode}_surv_high": surv_high.cpu().numpy(),
        f"{pull_mode}_engaged_new": engaged_max.cpu().numpy(),
        f"{pull_mode}_work_rupt": work_acc.cpu().numpy(),
        f"{pull_mode}_peel_lift": peel_lift_mid.cpu().numpy(),
        f"{pull_mode}_pep_strain": pep_strain_mid.cpu().numpy(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[m28] shear catch-bond simulator on device={device}", flush=True)

    ix = pd.read_csv(IDX)
    tasks = [
        (r.complex_id, int(r.a_cdr3_start), int(r.a_cdr3_end),
         int(r.b_cdr3_start), int(r.b_cdr3_end), PRED)
        for r in ix.itertuples(index=False)
        if os.path.isdir(f"{PRED}/{r.complex_id}")
    ]
    if args.limit > 0:
        tasks = tasks[:args.limit]

    # Step 1: Parallel PDB parsing & contact bonus prep
    prepped = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_prep_complex, tasks, chunksize=16)):
            if res is not None:
                prepped.append(res)
            if (i + 1) % 1000 == 0:
                print(f"  parsed {i+1}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    # Flatten (complex_idx, seed_idx) structures for fast GPU batching
    flat_items = []
    flat_cidx = []
    for ci, (cid, seeds) in enumerate(prepped):
        for s_item in seeds:
            flat_items.append(s_item)
            flat_cidx.append(ci)
    print(f"[m28] running 3 steered pulling modes x {len(flat_items)} structures on {device}...", flush=True)

    # Step 2: Run fwd, rev, norm pulling on GPU in batches
    mode_results = {}
    for mode in ("fwd", "rev", "norm"):
        chunks = {}
        for st in range(0, len(flat_items), args.batch):
            res = simulate_batch(flat_items[st:st + args.batch], device, pull_mode=mode)
            for k, v in res.items():
                chunks.setdefault(k, []).append(v)
        for k, v in chunks.items():
            mode_results[k] = np.concatenate(v)
        print(f"  pull mode={mode} complete ({time.time()-t0:.1f}s)", flush=True)

    # Step 3: Derive per-structure catch-bond anisotropy & aggregate mean/std over 5 seeds per complex
    n_struct = len(flat_items)
    struct_df = pd.DataFrame({"cidx": flat_cidx, **mode_results})
    struct_df["shear_f_rupt50_max"] = np.maximum(struct_df["fwd_f_rupt50"], struct_df["rev_f_rupt50"])
    struct_df["shear_f_rupt50_mean"] = 0.5 * (struct_df["fwd_f_rupt50"] + struct_df["rev_f_rupt50"])
    struct_df["shear_surv_mid_max"] = np.maximum(struct_df["fwd_surv_mid"], struct_df["rev_surv_mid"])
    struct_df["shear_surv_high_max"] = np.maximum(struct_df["fwd_surv_high"], struct_df["rev_surv_high"])
    struct_df["shear_engaged_tot"] = struct_df["fwd_engaged_new"] + struct_df["rev_engaged_new"]
    struct_df["shear_work_max"] = np.maximum(struct_df["fwd_work_rupt"], struct_df["rev_work_rupt"])
    struct_df["catch_anisotropy_rupt"] = struct_df["shear_f_rupt50_max"] / np.maximum(struct_df["norm_f_rupt50"], 0.08)
    struct_df["catch_anisotropy_surv"] = struct_df["shear_surv_mid_max"] - struct_df["norm_surv_mid"]
    struct_df["shear_peel_lift_min"] = np.minimum(struct_df["fwd_peel_lift"], struct_df["rev_peel_lift"])

    feat_cols = [c for c in struct_df.columns if c != "cidx"]
    grp = struct_df.groupby("cidx")[feat_cols]
    mean_df = grp.mean().add_prefix("mean_")
    std_df = grp.std(ddof=0).fillna(0.0).add_prefix("std_")
    agg = pd.concat([mean_df, std_df], axis=1).reset_index()
    agg["complex_id"] = [prepped[i][0] for i in agg["cidx"]]
    agg = agg.drop(columns=["cidx"]).sort_values("complex_id").reset_index(drop=True)
    # Put complex_id first
    cols = ["complex_id"] + [c for c in agg.columns if c != "complex_id"]
    agg = agg[cols]
    agg.to_csv(args.out, index=False, float_format=FLOAT_FMT)
    print(f"[m28] wrote {len(agg)} complexes x {agg.shape[1]} cols -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

