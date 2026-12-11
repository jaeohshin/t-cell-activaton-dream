"""
Generate publication-quality Korean summary figures (SVG + 240-DPI PNG via Inkscape)
directly from the verified M21-M26 CSV/JSON outputs:
  1. results/figs/overnight_01_trajectory.png  (All stages: CV vs 8-Cluster vs 6-Far)
  2. results/figs/overnight_02_ablation.png    (M23b feature groups & top univariate signals)
  3. results/figs/overnight_03_per_peptide.png (14-peptide breakdown: Base 108 vs Extra3D vs GNN)
"""
import html
import json
import os
import subprocess
import pandas as pd

R = "/data/work/dream/results"
FIG = f"{R}/figs"
os.makedirs(FIG, exist_ok=True)

FONT = "Noto Sans CJK KR, Noto Sans, sans-serif"
NAVY = "#1D4ED8"
NAVY_DARK = "#1E3A8A"
ORANGE = "#D97706"
TEAL = "#0D9488"
SLATE = "#64748B"
RED = "#DC2626"
GRAY_LIGHT = "#CBD5E1"
BG = "#FFFFFF"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"


def esc(s):
    return html.escape(str(s), quote=True)


def svg_header(w, h):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{BG}"/>',
        f'<style>text {{ font-family: {FONT}; fill: {TEXT}; }}</style>',
    ]


def to_png(svg_path, png_path, dpi=220):
    subprocess.run(
        ["inkscape", svg_path, "--export-type=png", f"--export-filename={png_path}", f"--export-dpi={dpi}"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def make_fig1(master, m21):
    # Combine M21 baselines with M26 stages
    all_df = pd.concat([m21.assign(stage="M21"), master], ignore_index=True).drop_duplicates("model", keep="last")
    by_m = all_df.set_index("model")

    items = [
        ("Seq_NetTCR22_Official", "NetTCR-2.2 (공식 서열)", "seq"),
        ("Seq_ERGO2_Official", "ERGO-II (공식 서열)", "seq"),
        ("Scaffold_Only_156d", "배경 스캐폴드만 156d (M21)", "trap"),
        ("M13c_Full_enFoldX_212d", "전체 enFoldX 212d (M21)", "base"),
        ("Interface_Plus_Pep_108d", "계면 전용 108d (M21 기준선)", "base"),
        ("Ext_Biophys_SASA_only", "1단계: ΔSASA·접촉화학 44d만", "s1"),
        ("Ext_Clean_NoGlobalConf_rank", "1단계: 순수 계면 103d + 랭킹 ★", "best"),
        ("Ext_Full_111d_rank", "1단계: 신규 3D 111d + 랭킹 ★", "best"),
        ("Ext_Clean_NoGlobalConf_residLen", "1단계: 103d 길이 잔차 제거", "s1"),
        ("M23_Iface109_plus_Ext3D_rank_ens", "1단계: 109d+신규3D (최저편향)", "s1"),
        ("M24_ExtFull_plus_pMHC_delta_rank", "2단계: +142 pMHC 유도적합", "s2"),
        ("M25_GNN_5seed_MIL", "3단계: GNN (Atchley 포함)", "trap"),
        ("M25c_GNN_PurePhys_NoAA", "3단계: 순수 물리 GNN (No-AA)", "s3"),
    ]

    W, H = 1280, 810
    ml, mr, mt, mb = 325, 85, 132, 65
    pw = W - ml - mr
    ph = H - mt - mb
    xmin, xmax = 0.40, 0.72

    def sx(v):
        return ml + (v - xmin) / (xmax - xmin) * pw

    svg = svg_header(W, H)
    svg.append(f'<text x="{ml}" y="42" font-size="22" font-weight="700">전체 실험 궤적 비교: 학습 CV vs 미지 펩타이드 일반화 (n = 1,857 테스트)</text>')
    svg.append(f'<text x="{ml}" y="68" font-size="13.5" fill="{MUTED}">동일 5,000개 Boltz-2 5-seed 코호트 기준 · 서열/스캐폴드/Atchley-GNN은 CV만 높고 붕괴, 1단계 3D 계면 물리 모델이 0.60 돌파</text>')

    # Legend
    lx = ml
    ly = 92
    leg = [
        (NAVY, "8-Cluster AUROC (균형 일반화)", "rect"),
        (ORANGE, "6-Far AUROC (비-A*02·결정구조 미지)", "rect"),
        (TEAL, "within-HLA AUROC", "diamond"),
        (RED, "5-fold Train CV (과적합 확인용)", "circle"),
    ]
    for col, lbl, kind in leg:
        if kind == "rect":
            svg.append(f'<rect x="{lx}" y="{ly-11}" width="14" height="12" rx="2" fill="{col}"/>')
        elif kind == "circle":
            svg.append(f'<circle cx="{lx+7}" cy="{ly-5}" r="5.5" fill="{col}" stroke="#fff" stroke-width="1"/>')
        else:
            svg.append(f'<polygon points="{lx+7},{ly-11} {lx+13},{ly-5} {lx+7},{ly+1} {lx+1},{ly-5}" fill="{col}"/>')
        svg.append(f'<text x="{lx+20}" y="{ly}" font-size="12.5" fill="{TEXT}">{esc(lbl)}</text>')
        lx += 245 if len(lbl) > 18 else 195

    # Grid lines
    for tv in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        x = sx(tv)
        is_rand = abs(tv - 0.50) < 1e-6
        stroke = "#334155" if is_rand else GRID
        dash = 'stroke-dasharray="6,4"' if is_rand else ""
        sw = "1.8" if is_rand else "1.0"
        svg.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{H-mb}" stroke="{stroke}" stroke-width="{sw}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{H-mb+22}" font-size="12" text-anchor="middle" fill="{MUTED}">{tv:.2f}</text>')
    svg.append(f'<text x="{sx(0.50):.1f}" y="{mt-10}" font-size="11.5" text-anchor="middle" fill="#334155" font-weight="700">랜덤 (0.50)</text>')
    svg.append(f'<text x="{ml + pw/2:.1f}" y="{H-18}" font-size="13" text-anchor="middle" font-weight="700" fill="{MUTED}">Macro AUROC (높을수록 우수)</text>')

    row_h = ph / len(items)
    for i, (key, label, cat) in enumerate(items):
        r = by_m.loc[key]
        yc = mt + (i + 0.5) * row_h
        if cat == "best":
            svg.append(f'<rect x="18" y="{mt + i*row_h + 2:.1f}" width="{W-36}" height="{row_h - 4:.1f}" rx="6" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1"/>')
        elif i % 2 == 1:
            svg.append(f'<rect x="18" y="{mt + i*row_h + 2:.1f}" width="{W-36}" height="{row_h - 4:.1f}" rx="4" fill="#F8FAFC"/>')

        fw = "700" if cat in ("best", "trap") else "500"
        lcol = NAVY_DARK if cat == "best" else (RED if cat == "trap" else TEXT)
        svg.append(f'<text x="{ml-12}" y="{yc+4:.1f}" font-size="13" font-weight="{fw}" text-anchor="end" fill="{lcol}">{esc(label)}</text>')

        v8 = float(r["macro_auroc_8cl"])
        v6 = float(r["macro_auroc_6far"])
        vw = float(r["auroc_within"])
        vcv = r.get("cv_macro_auroc")

        # Bars from 0.40
        bh = row_h * 0.30
        w8 = max(2.0, sx(v8) - sx(xmin))
        w6 = max(2.0, sx(v6) - sx(xmin))
        svg.append(f'<rect x="{sx(xmin):.1f}" y="{yc - bh - 1:.1f}" width="{w8:.1f}" height="{bh:.1f}" rx="2" fill="{NAVY}"/>')
        svg.append(f'<rect x="{sx(xmin):.1f}" y="{yc + 1:.1f}" width="{w6:.1f}" height="{bh:.1f}" rx="2" fill="{ORANGE}"/>')

        # Labels on bars
        svg.append(f'<text x="{sx(v8)+5:.1f}" y="{yc - 3:.1f}" font-size="11.5" font-weight="700" fill="{NAVY_DARK}">{v8:.3f}</text>')
        svg.append(f'<text x="{sx(v6)+5:.1f}" y="{yc + bh + 1:.1f}" font-size="11.5" font-weight="600" fill="#B45309">{v6:.3f}</text>')

        # within-HLA diamond
        if pd.notna(vw):
            xw = sx(vw)
            svg.append(f'<polygon points="{xw:.1f},{yc-5:.1f} {xw+5:.1f},{yc:.1f} {xw:.1f},{yc+5:.1f} {xw-5:.1f},{yc:.1f}" fill="{TEAL}" stroke="#fff" stroke-width="0.8"/>')

        # CV circle + dashed overfitting connector if CV >> Test
        if pd.notna(vcv):
            xcv = sx(float(vcv))
            if float(vcv) - v8 > 0.08:
                svg.append(f'<line x1="{sx(v8)+40:.1f}" y1="{yc:.1f}" x2="{xcv:.1f}" y2="{yc:.1f}" stroke="{RED}" stroke-width="1.3" stroke-dasharray="3,2"/>')
            svg.append(f'<circle cx="{xcv:.1f}" cy="{yc:.1f}" r="5.2" fill="{RED}" stroke="#fff" stroke-width="1.3"/>')
            if float(vcv) - v8 > 0.05:
                svg.append(f'<text x="{xcv+8:.1f}" y="{yc+4:.1f}" font-size="11" fill="{RED}" font-weight="700">CV {float(vcv):.3f}</text>')
            elif cat == "best":
                svg.append(f'<text x="{max(sx(v8), sx(v6))+46:.1f}" y="{yc+4:.1f}" font-size="11" fill="{RED}" font-weight="700">(CV {float(vcv):.3f})</text>')

    svg.append("</svg>")
    sp, pp = f"{FIG}/overnight_01_trajectory.svg", f"{FIG}/overnight_01_trajectory.png"
    open(sp, "w").write("\n".join(svg))
    to_png(sp, pp)


def make_fig2(m23b, a23, a24):
    W, H = 1280, 620
    svg = svg_header(W, H)
    svg.append(f'<text x="45" y="42" font-size="22" font-weight="700">왜 1단계가 통했는가: 피처군 분해 감사 &amp; 핵심 단일 물리 신호</text>')
    svg.append(f'<text x="45" y="68" font-size="13.5" fill="{MUTED}">좌: M23b 피처군별 8-Cluster AUROC / AUC₀.₁ 분해 · 우: 학습 없이 단일 피처만으로 측정한 within-HLA 판별력</text>')

    # Left panel: M23b ablation
    ab_items = [
        ("Ext_GlobalConf_only", "전역 신뢰도만 (8d)"),
        ("Ext_Asym_ipTM_only", "비대칭 ipTM만 (12d)"),
        ("Ext_PDE_only", "PDE 거리 오차만 (32d)"),
        ("Ext_RMSD3D_only", "5-seed 3D RMSD만 (15d)"),
        ("Ext_Biophys_SASA_only", "ΔSASA·접촉화학만 (44d)"),
        ("Ext_Clean_NoGlobalConf", "순수 계면 통합 (103d)"),
        ("Ext_Clean_NoGlobalConf_rank", "순수 계면 103d + 랭킹 ★"),
    ]
    df_ab = m23b.set_index("model")
    lx0, ly0, lw, lh = 215, 118, 415, 430
    xmin, xmax = 0.46, 0.63

    def lsx(v):
        return lx0 + (v - xmin) / (xmax - xmin) * lw

    svg.append(f'<text x="{lx0}" y="{ly0-14}" font-size="15" font-weight="700">A. 1단계 피처군 기여도 분해 (8-Cluster)</text>')
    for tv in [0.48, 0.50, 0.54, 0.58, 0.62]:
        x = lsx(tv)
        is_r = abs(tv - 0.50) < 1e-6
        dash = 'stroke-dasharray="5,3"' if is_r else ""
        svg.append(f'<line x1="{x:.1f}" y1="{ly0}" x2="{x:.1f}" y2="{ly0+lh}" stroke="{"#334155" if is_r else GRID}" stroke-width="{"1.6" if is_r else "1"}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{ly0+lh+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tv:.2f}</text>')
    svg.append(f'<text x="{lx0 + lw/2:.1f}" y="{ly0+lh+44}" font-size="12.5" font-weight="700" text-anchor="middle" fill="{MUTED}">8-Cluster Macro AUROC (괄호: AUC₀.₁)</text>')

    rh = lh / len(ab_items)
    for i, (k, lbl) in enumerate(ab_items):
        r = df_ab.loc[k]
        yc = ly0 + (i + 0.5) * rh
        v = float(r["macro_auroc_8cl"])
        a01 = float(r["macro_auc01_8cl"])
        is_hi = "SASA" in k or "rank" in k
        col = NAVY if "rank" in k else (TEAL if "SASA" in k else ("#94A3B8" if "Global" in k else "#3B82F6"))
        if is_hi:
            svg.append(f'<rect x="24" y="{ly0+i*rh+4:.1f}" width="{lx0+lw+25}" height="{rh-8:.1f}" rx="5" fill="#F0FDFA" stroke="#99F6E4" stroke-width="1"/>')
        svg.append(f'<text x="{lx0-10}" y="{yc+4:.1f}" font-size="12.5" font-weight="{"700" if is_hi else "500"}" text-anchor="end">{esc(lbl)}</text>')
        bw = max(4.0, lsx(v) - lsx(xmin))
        bh = rh * 0.52
        svg.append(f'<rect x="{lsx(xmin):.1f}" y="{yc-bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lsx(v)+6:.1f}" y="{yc+4:.1f}" font-size="12" font-weight="700" fill="{TEXT}">{v:.3f} ({a01:.3f})</text>')

    # Right panel: Top univariate physical signals (within-HLA)
    rx0, ry0, rw, rh_tot = 890, 118, 330, 430
    uni = [
        ("rmsd3d_pep_cdr3a_mean", "-", 0.5943, "CDR3α 5-seed RMSD (펩타이드 정렬)"),
        ("rmsd3d_mhc_cdr3a_mean", "-", 0.5883, "CDR3α 5-seed RMSD (MHC 정렬)"),
        ("std_pde_B_P_max", "-", 0.5851, "TCRβ–펩타이드 PDE 분산 (std)"),
        ("std_ncont6_cdr3a_P", "-", 0.5848, "CDR3α 6Å 접촉 수 일관성 (std)"),
        ("std_bsa_pep_apolar_frac", "-", 0.5794, "비극성 ΔSASA 비율 일관성 (std)"),
        ("std_pde_A_P_mean", "-", 0.5791, "TCRα–펩타이드 PDE 분산 (std)"),
        ("ratio_plddt_P_bound_unb", "+", a24["univariate_pmhc_deltas_within"][0]["auroc_within"], "결합/비결합 펩타이드 pLDDT 비 (2단계)"),
        ("induced_fit_pep_rmsd_std", "-", a24["univariate_pmhc_deltas_within"][1]["auroc_within"], "유도 적합 펩타이드 변위 std (2단계)"),
    ]
    # Sync exact values from a23 for top 6
    a23_map = {x["feature"]: x["auroc"] for x in a23["top_15_univariate_ext_features_within_hla"]}
    rxmin, rxmax = 0.50, 0.615

    def rsx(v):
        return rx0 + (v - rxmin) / (rxmax - rxmin) * rw

    svg.append(f'<text x="{rx0-195}" y="{ry0-14}" font-size="15" font-weight="700">B. 무학습 단일 피처 판별력 (within-HLA AUROC)</text>')
    for tv in [0.50, 0.53, 0.56, 0.59]:
        x = rsx(tv)
        is_r = abs(tv - 0.50) < 1e-6
        dash = 'stroke-dasharray="5,3"' if is_r else ""
        svg.append(f'<line x1="{x:.1f}" y1="{ry0}" x2="{x:.1f}" y2="{ry0+rh_tot}" stroke="{"#334155" if is_r else GRID}" stroke-width="{"1.6" if is_r else "1"}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{ry0+rh_tot+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tv:.2f}</text>')
    svg.append(f'<text x="{rx0 + rw/2:.1f}" y="{ry0+rh_tot+44}" font-size="12.5" font-weight="700" text-anchor="middle" fill="{MUTED}">단일 변수 within-HLA AUROC (−: 작을수록 양성, +: 클수록 양성)</text>')

    rrh = rh_tot / len(uni)
    for i, (feat, dsign, val, kname) in enumerate(uni):
        v = a23_map.get(feat, val)
        yc = ry0 + (i + 0.5) * rrh
        is_s2 = "2단계" in kname
        col = ORANGE if is_s2 else NAVY
        svg.append(f'<text x="{rx0-10}" y="{yc+4:.1f}" font-size="12" text-anchor="end">[{dsign}] {esc(kname)}</text>')
        bw = max(4.0, rsx(v) - rsx(rxmin))
        bh = rrh * 0.52
        svg.append(f'<rect x="{rsx(rxmin):.1f}" y="{yc-bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{rsx(v)+6:.1f}" y="{yc+4:.1f}" font-size="12" font-weight="700">{v:.3f}</text>')

    svg.append("</svg>")
    sp, pp = f"{FIG}/overnight_02_ablation.svg", f"{FIG}/overnight_02_ablation.png"
    open(sp, "w").write("\n".join(svg))
    to_png(sp, pp)


def make_fig3(p23, p25):
    df = p23.merge(p25[["peptide", "auroc", "auc01"]].rename(columns={"auroc": "gnn_auroc", "auc01": "gnn_auc01"}), on="peptide")
    # Order: 6-Far first, then A*02
    df = df.sort_values(["is_far_non_a02", "M23_Extra3D_Only_ens_auroc"], ascending=[False, False]).reset_index(drop=True)

    W, H = 1280, 680
    ml, mr, mt, mb = 85, 50, 120, 125
    pw = W - ml - mr
    ph = H - mt - mb
    ymin, ymax = 0.25, 0.85

    def sy(v):
        return mt + (ymax - v) / (ymax - ymin) * ph

    svg = svg_header(W, H)
    svg.append(f'<text x="{ml}" y="42" font-size="22" font-weight="700">14종 미지 테스트 펩타이드별 성능 변화: 기존 108d vs 신규 3D vs GNN</text>')
    svg.append(f'<text x="{ml}" y="68" font-size="13.5" fill="{MUTED}">6-Far 비-A*02 완전 미지 영역(좌 6종)에서 신규 3D 피처가 LTDEMIAQY(+0.245)·RAKFKQLL(+0.113) 급상승, 반면 GNN은 과적합 붕괴</text>')

    # Legend
    lx, ly = ml, 94
    for col, lbl in [(SLATE, "기존 계면 108d (M21 기준선)"), (NAVY, "1단계 신규 3D 계면 (Extra3D)"), (RED, "3단계 GNN (Atchley 포함, 과적합)")]:
        svg.append(f'<rect x="{lx}" y="{ly-11}" width="14" height="12" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx+20}" y="{ly}" font-size="12.5">{esc(lbl)}</text>')
        lx += 245

    # Horizontal grid
    for tv in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        y = sy(tv)
        is_r = abs(tv - 0.50) < 1e-6
        dash = 'stroke-dasharray="6,4"' if is_r else ""
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{W-mr}" y2="{y:.1f}" stroke="{"#334155" if is_r else GRID}" stroke-width="{"1.8" if is_r else "1"}" {dash}/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{tv:.2f}</text>')
    svg.append(f'<text x="26" y="{mt + ph/2:.1f}" font-size="13" font-weight="700" text-anchor="middle" transform="rotate(-90, 26, {mt + ph/2:.1f})" fill="{MUTED}">Per-Peptide AUROC</text>')

    # Background shading for 6-Far vs A*02
    n_far = int(df.is_far_non_a02.sum())
    gw = pw / len(df)
    svg.append(f'<rect x="{ml}" y="{mt}" width="{n_far*gw:.1f}" height="{ph}" fill="#FFF7ED" opacity="0.65"/>')
    svg.append(f'<text x="{ml + n_far*gw/2:.1f}" y="{mt+18}" font-size="12.5" font-weight="700" text-anchor="middle" fill="#B45309">6-Far (비-A*02 · 학습/결정구조 모두 미지)</text>')
    svg.append(f'<text x="{ml + n_far*gw + (len(df)-n_far)*gw/2:.1f}" y="{mt+18}" font-size="12.5" font-weight="700" text-anchor="middle" fill="{NAVY_DARK}">HLA-A*02:01 계열 (GILGFVFTL + NLV* 7종)</text>')
    svg.append(f'<line x1="{ml + n_far*gw:.1f}" y1="{mt}" x2="{ml + n_far*gw:.1f}" y2="{mt+ph}" stroke="#CBD5E1" stroke-width="1.5" stroke-dasharray="4,3"/>')

    bw = gw * 0.24
    y0 = sy(0.25)
    for i, r in df.iterrows():
        xc = ml + (i + 0.5) * gw
        v_base = float(r["base108_auroc"])
        v_ext = float(r["M23_Extra3D_Only_ens_auroc"])
        v_gnn = float(r["gnn_auroc"])
        for offset, val, col in [(-bw * 1.1, v_base, SLATE), (0.0, v_ext, NAVY), (bw * 1.1, v_gnn, RED)]:
            x = xc + offset - bw / 2
            y = sy(val)
            h = max(2.0, y0 - y)
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{xc:.1f}" y="{sy(v_ext)-5:.1f}" font-size="10" font-weight="700" text-anchor="middle" fill="{NAVY_DARK}" stroke="#FFFFFF" stroke-width="3.5" paint-order="stroke">{v_ext:.2f}</text>')
        svg.append(f'<text x="{xc:.1f}" y="{mt+ph+18:.1f}" font-size="11" font-weight="600" text-anchor="end" transform="rotate(-32, {xc:.1f}, {mt+ph+18:.1f})">{esc(r["peptide"])} (n={int(r["n"])})</text>')

    svg.append("</svg>")
    sp, pp = f"{FIG}/overnight_03_per_peptide.svg", f"{FIG}/overnight_03_per_peptide.png"
    open(sp, "w").write("\n".join(svg))
    to_png(sp, pp)


def main():
    m21 = pd.read_csv(f"{R}/M21_final_summary.csv")
    master = pd.read_csv(f"{R}/M26_overnight_master_table.csv")
    m23b = pd.read_csv(f"{R}/M23b_stage1_ablation.csv")
    a23 = json.load(open(f"{R}/M23_stage1_audit.json"))
    a24 = json.load(open(f"{R}/M24_stage2_audit.json"))
    p23 = pd.read_csv(f"{R}/M23_stage1_per_peptide.csv")
    p25 = pd.read_csv(f"{R}/M25_stage3_per_peptide.csv")

    make_fig1(master, m21)
    make_fig2(m23b, a23, a24)
    make_fig3(p23, p25)
    print("Generated 3 Korean summary figures in", FIG)


if __name__ == "__main__":
    main()
