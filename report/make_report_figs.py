"""
Generate clean, self-contained bilingual (Korean + English) figures for the
CASP-DREAM TAP Challenge pre-research report using SVG -> Inkscape (240 DPI PNG).

Outputs inside /data/work/dream/report/figs/:
  - fig_mech_en.png
  - fig_progression_kr.png, fig_progression_en.png
  - fig_immrep_tapas_kr.png, fig_immrep_tapas_en.png
  - fig_boltz_overconf_kr.png, fig_boltz_overconf_en.png
  - fig_smd_compare_kr.png, fig_smd_compare_en.png
  - fig_strategy_pipeline_kr.png, fig_strategy_pipeline_en.png
  - fig_strategy_map_kr.png, fig_strategy_map_en.png
  - fig_3engine_kr.png, fig_3engine_en.png
"""
import html
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = "/data/work/dream"
FIG = f"{ROOT}/report/figs"
os.makedirs(FIG, exist_ok=True)

FONT = "Noto Sans CJK KR, Noto Sans, sans-serif"
NAVY = "#1D4ED8"
NAVY_DARK = "#1E3A8A"
BLUE_MID = "#2F6FB5"
TEAL = "#0D9488"
GREEN = "#15803D"
ORANGE = "#D97706"
RED = "#DC2626"
PURPLE = "#6C4BB0"
SLATE = "#64748B"
GRAY_LIGHT = "#E2E8F0"
BORDER = "#CBD5E1"
BG = "#FFFFFF"
TEXT = "#0F172A"
MUTED = "#475569"
AMBER_T = "#B45309"
BG_SOFT = "#F8FAFC"


def esc(s):
    return html.escape(str(s), quote=True)


def svg_header(w, h):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="{TEXT}">',
        f'<rect width="{w}" height="{h}" fill="{BG}"/>',
        # The default text colour is set on the root <svg> as an inherited
        # presentation attribute, NOT as a CSS rule.  A CSS type selector
        # (text { fill: ... }) outranks a child's own fill="..." attribute, so
        # white-on-colour labels would silently render dark navy.  Inheritance
        # loses to the child's attribute, which is what we want here.
        f'<style>text {{ font-family: {FONT}; }}</style>',
    ]


def to_png(svg_path, png_path, dpi=240):
    subprocess.run(
        [
            "inkscape",
            svg_path,
            "--export-type=png",
            f"--export-filename={png_path}",
            f"--export-dpi={dpi}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def write_and_render(name, lines, dpi=240):
    svg_path = f"{FIG}/{name}.svg"
    png_path = f"{FIG}/{name}.png"
    with open(svg_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    to_png(svg_path, png_path, dpi=dpi)
    print(f"Wrote {png_path}")


def make_fig_mech_en():
    """Faithful English counterpart of results/figs/fig_mech.svg."""
    with open(f"{ROOT}/results/figs/fig_mech.svg", encoding="utf-8") as fh:
        s = fh.read()

    replacements = [
        ("T세포 활성화 — 현재 가장 잘 받아들여지는 메커니즘",
         "T-Cell Activation — Five-Step Mechanistic Cascade"),
        ("지금 가장 잘 받아들여지는 그림",
         "Accepted Physical Mechanism of TCR Triggering"),
        ("결합 하나로 켜지는 게 아니라, 다섯 단계가 겹쳐서 켜진다.",
         "Binding alone does not flip the switch: five physical stages must align."),
        ("TCR이 펩타이드를 들고 있는 HLA에 붙는다. 결합력 자체는 약하고, 붙었다는 사실만으로는 아무것도",
         "TCR binds the peptide–HLA complex weakly (µM range). Docking alone cannot initiate signaling,"),
        ("켜지지 않는다. 신호를 내는 CD3 꼬리는 아직 막에 붙어 가려져 있다.",
         "because the intracellular CD3 ITAM tails remain tucked into the lipid bilayer."),
        ("결합한 복합체의 높이는 13~15 nm다. 신호를 끄는 효소 CD45는 ~50 nm로 훨씬 커서 그 좁은 틈에",
         "The TCR–pMHC span (13–15 nm) pinches the cell junction. Bulky CD45 phosphatases (~50 nm) are"),
        ("들어오지 못하고 바깥으로 밀려난다. 그 자리만 켜는 쪽으로 균형이 기운다.",
         "sterically pushed out, tipping the local kinase/phosphatase balance toward phosphorylation."),
        ("T세포는 결합을 가만히 두지 않고 세포골격으로 pN 단위로 당긴다. 진짜 항원은 당길수록 오히려 더",
         "Actin cytoskeleton pulls at ~10 pN across the bond. True agonists form catch bonds that resist"),
        ("오래 버티고(초록), 가짜는 당기는 즉시 떨어진다(빨강). 작던 차이가 크게 벌어진다.",
         "rupture (green), while non-agonists slip off immediately (red), amplifying tiny affinity gaps."),
        ("버티는 동안 수용체 복합체가 닫힌 형태에서 열린 형태로 바뀐다. 형태를 고정해 두면 활성화가 되지",
         "Sustained tension triggers an allosteric opening across V-C domains and CD3 chains. Locking"),
        ("않는다 — 곁다리가 아니라 원인임이 실험으로 확인된 단계다.",
         "this transition experimentally aborts signaling—proving conformation change is causal, not passive."),
        ("열리면 세포 안쪽 꼬리가 막에서 풀려 인산화되고(P), ZAP-70부터 하류가 차례로 켜진다. 이어지는",
         "Opening frees CD3 ITAM tails for Lck phosphorylation (P), recruiting ZAP-70. Sequential"),
        ("회로가 약한 차이를 날카로운 켜짐/꺼짐으로 바꾼다.",
         "proofreading steps convert analog lifetime differences into a digital T-cell activation switch."),
        ("판정 기준은 ‘얼마나 세게 붙나’가 아니다.",
         "Core Criterion: Not 'How tightly does it bind in equilibrium?'"),
        ("‘힘을 받으면서 얼마나 버티는가’, 그리고 ‘그게 수용체의 형태를 바꾸는가’이다. 2~4단계가 판별의 핵심이고, 서열에서 바로 읽히지 않는 부분도 여기다.",
         "It is whether the interface holds under pN load and shifts TCR/CD3 conformation (Steps 2–4)—signals invisible in static sequences alone."),
        ("끄는 효소가 밀려난다", "2. Kinetic Segregation Excludes CD45"),
        ("안쪽 꼬리가 켜지고 증폭된다", "5. ITAM Release, ZAP-70 &amp; Kinetic Proofreading"),
        ("약하게 붙는다", "1. Initial Low-Affinity Docking"),
        ("세포가 당긴다", "3. Piconewton Force &amp; Catch-Bond Selection"),
        ("수용체가 열린다", "4. Allosteric Receptor Conformational Opening"),
        ("꼬리는 막에 붙어 차폐", "CD3 tails shielded in membrane"),
        ("닫힘 (쉬는 상태)", "Closed (Resting)"),
        ("열림 (활성 가능)", "Open (Active)"),
        ("액틴이 아래로 당긴다", "Cytoskeleton pulls"),
        ("결합력은 약하다", "Affinity is low"),
        ("붙어도 아직", "Docking alone"),
        ("아무 일도 없다", "starts nothing"),
        ("항원제시세포", "APC (Target)"),
        ("펩타이드–HLA", "Peptide–HLA"),
        ("13~15 nm", "13–15 nm"),
        ("CD45 ~50 nm", "CD45 ~50 nm"),
        ("밀려난다", "Excluded"),
        ("✕ 못 들어옴", "✕ Blocked"),
        ("진짜 항원", "Agonist"),
        ("가짜", "Decoy"),
        ("항원+힘", "Load + Ag"),
        ("출력", "Signal"),
        ("T세포", "T Cell"),
    ]
    for old, new in replacements:
        assert old in s, f"Missing string in fig_mech.svg: {old}"
        s = s.replace(old, new)
    s = s.replace('<text x="248" y="380" font-size="9.86" fill="#5b6676">수명</text>',
                  '<text x="252" y="376" font-size="9.2" fill="#5b6676" text-anchor="end">Life</text>')
    svg_path = f"{FIG}/fig_mech_en.svg"
    png_path = f"{FIG}/fig_mech_en.png"
    with open(svg_path, "w", encoding="utf-8") as fh:
        fh.write(s)
    to_png(svg_path, png_path, dpi=240)
    print(f"Wrote {png_path}")


def make_fig_progression(lang):
    """M0..M31 verified benchmark progression on unseen 5K peptides (n=1,857)."""
    is_kr = lang == "kr"
    # Rows: (label, tag, cv, a8cl, a6far, resid8cl)
    rows = [
        ("NetTCR-2.2 (서열 SOTA)" if is_kr else "NetTCR-2.2 (Sequence SOTA)", "seq", 0.995, 0.471, 0.464, None),
        ("ERGO-II (서열 SOTA)" if is_kr else "ERGO-II (Sequence SOTA)", "seq", 0.994, 0.495, 0.467, None),
        ("ESM-2 미세조정 (서열)" if is_kr else "ESM-2 Finetune (Sequence)", "seq", 0.939, 0.523, 0.517, None),
        ("배경 스캐폴드만 156d (M21)" if is_kr else "Scaffold Only 156d (M21 trap)", "trap", 0.700, 0.520, 0.519, None),
        ("GNN + Atchley (M25 과적합)" if is_kr else "GNN + Atchley (M25 overfit)", "trap", 0.673, 0.463, 0.448, None),
        ("전체 enFoldX 212d (M13c)" if is_kr else "Full enFoldX 212d (M13c)", "base", 0.698, 0.548, 0.539, None),
        ("계면 전용 108d (M21)" if is_kr else "Interface Only 108d (M21)", "base", 0.666, 0.568, 0.546, 0.573),
        ("확장 3D 계면 103d (M23)" if is_kr else "Clean 3D Iface 103d (M23)", "good", 0.585, 0.607, 0.601, 0.597),
        ("+물리·전단 114d (M29b)" if is_kr else "+Physics & Shear 114d (M29b)", "good", 0.593, 0.611, 0.597, 0.607),
        ("Within-HLA 차분 103d (M30)" if is_kr else "Within-HLA Diff 103d (M30)", "good", 0.594, 0.610, 0.605, 0.599),
        ("+NMA·직교동역학 138d (M32 과적합)" if is_kr else "+NMA/OrthDyn 138d (M32 overfit)", "trap", 0.658, 0.562, 0.536, 0.565),
        ("+TAPAS 5-시드 126d (M31)" if is_kr else "+TAPAS 5-Seed 126d (M31)", "good", 0.592, 0.613, 0.607, 0.607),
        ("+MD5 비대칭 131d (M32b 최고 ★)" if is_kr else "+MD5 Asymmetry 131d (M32b ★)", "best", 0.595, 0.615, 0.611, 0.609),
    ]

    W, H = 1280, 780
    ml, mr, mt, mb = 290, 85, 118, 96
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 0.42, 0.74
    # Break axis > 0.74 visually for CV 0.93-0.99 or plot unseen [0.42..0.74] + annotation badge for Seen CV!
    # Plotting unseen generalization cleanly on [0.42..0.66] with Seen CV column gives crystal clarity!
    xmin, xmax = 0.42, 0.66
    x_cv_col = ml + pw - 95
    pw_bar = pw - 135

    def sx(v):
        return ml + (v - xmin) / (xmax - xmin) * pw_bar

    svg = svg_header(W, H)
    title = ("미지 펩타이드 일반화 성능 궤적 (VDJdb 5K 테스트, n = 1,857)" if is_kr
             else "Unseen-Peptide Generalization Trajectory (VDJdb 5K Test, n = 1,857)")
    sub = ("기존 서열 모델은 학습/유사 펩타이드(Seen CV)만 암기하고 미지 항원에서 0.50 근처로 붕괴 — 스캐폴드 제거 + 5-시드 TAPAS + MD 비대칭이 0.615 달성"
           if is_kr else
           "Sequence & scaffold models memorize Seen CV (0.70–0.99) then collapse on unseen peptides; interface physics + MD5 asymmetry reach 0.615")
    svg.append(f'<text x="36" y="40" font-size="21" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="36" y="65" font-size="13" fill="{MUTED}">{esc(sub)}</text>')

    # Legend
    leg_items = [
        (NAVY, "8-클러스터 Macro AUROC" if is_kr else "8-Cluster Macro AUROC"),
        (TEAL, "6-Far (비 A*02 미지 표적)" if is_kr else "6-Far (Non-A*02 Unseen)"),
        (ORANGE, "CDR3 길이 잔차 제거 (_residLen)" if is_kr else "CDR3-Length Residualized (_residLen)"),
    ]
    lx = ml
    for col, lbl in leg_items:
        svg.append(f'<rect x="{lx}" y="86" width="16" height="10" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx+22}" y="95" font-size="12.5" font-weight="600">{esc(lbl)}</text>')
        lx += 260 if is_kr else 270

    # Grid & 0.50 random line
    for tick in [0.45, 0.50, 0.55, 0.60, 0.65]:
        x = sx(tick)
        dash = 'stroke-dasharray="5,4"' if tick == 0.50 else ""
        stroke = RED if tick == 0.50 else GRAY_LIGHT
        sw = "1.6" if tick == 0.50 else "1"
        svg.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="{stroke}" stroke-width="{sw}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{mt+ph+22}" font-size="12" text-anchor="middle" fill="{MUTED}">{tick:.2f}</text>')

    svg.append(f'<text x="{sx(0.50):.1f}" y="{mt-8}" font-size="11.5" text-anchor="middle" fill="{RED}" font-weight="700">{"무작위 0.50" if is_kr else "Random 0.50"}</text>')
    svg.append(f'<text x="{sx(0.54):.1f}" y="{mt+ph+45}" font-size="13" text-anchor="middle" font-weight="700">{"미지 펩타이드 테스트 AUROC (높을수록 우수)" if is_kr else "Unseen-Peptide Test AUROC (Higher is better)"}</text>')
    svg.append(f'<text x="{x_cv_col+45}" y="{mt-8}" font-size="12" text-anchor="middle" font-weight="700" fill="{MUTED}">{"학습 CV" if is_kr else "Seen CV"}</text>')

    n = len(rows)
    rh = ph / n
    for i, (lbl, tag, cv, a8, a6, res) in enumerate(rows):
        yc = mt + (i + 0.5) * rh
        if i % 2 == 0:
            svg.append(f'<rect x="28" y="{yc-rh*0.46:.1f}" width="{W-56}" height="{rh*0.92:.1f}" rx="4" fill="#F8FAFC"/>')
        if tag == "best":
            svg.append(f'<rect x="28" y="{yc-rh*0.46:.1f}" width="{W-56}" height="{rh*0.92:.1f}" rx="4" fill="#EFF6FF" stroke="{NAVY}" stroke-width="1.2"/>')

        lbl_col = RED if tag in ("seq", "trap") else (NAVY_DARK if tag == "best" else TEXT)
        fw = "700" if tag == "best" else "500"
        svg.append(f'<text x="{ml-14}" y="{yc+5:.1f}" font-size="13" text-anchor="end" font-weight="{fw}" fill="{lbl_col}">{esc(lbl)}</text>')

        # Bars for 8-cluster & 6-far
        x0 = sx(xmin)
        c8 = RED if tag in ("seq", "trap") else (NAVY_DARK if tag == "best" else NAVY)
        c6 = "#FCA5A5" if tag in ("seq", "trap") else TEAL
        w8 = max(2, sx(a8) - x0)
        w6 = max(2, sx(a6) - x0)
        svg.append(f'<rect x="{x0:.1f}" y="{yc-13:.1f}" width="{w8:.1f}" height="11" rx="2" fill="{c8}"/>')
        if res is not None:
            xr = sx(res)
            svg.append(f'<circle cx="{xr:.1f}" cy="{yc-7.5:.1f}" r="4.8" fill="{ORANGE}" stroke="#FFFFFF" stroke-width="1.3"/>')
            tx = max(x0 + w8, xr) + 8
        else:
            tx = x0 + w8 + 6
        svg.append(f'<text x="{tx:.1f}" y="{yc-3.5:.1f}" font-size="11.5" font-weight="700" fill="{c8}">{a8:.3f}</text>')

        svg.append(f'<rect x="{x0:.1f}" y="{yc+2:.1f}" width="{w6:.1f}" height="10" rx="2" fill="{c6}"/>')
        svg.append(f'<text x="{x0+w6+6:.1f}" y="{yc+11:.1f}" font-size="11" fill="{c6 if tag not in ("seq","trap") else RED}">{a6:.3f}</text>')

        # Seen CV badge
        cv_col = RED if cv > 0.70 and a8 < 0.54 else MUTED
        cv_bg = "#FEE2E2" if cv > 0.70 and a8 < 0.54 else "#F1F5F9"
        svg.append(f'<rect x="{x_cv_col+12}" y="{yc-11:.1f}" width="66" height="22" rx="11" fill="{cv_bg}"/>')
        svg.append(f'<text x="{x_cv_col+45}" y="{yc+4:.1f}" font-size="12" text-anchor="middle" font-weight="700" fill="{cv_col}">{cv:.3f}</text>')

    # Callout for M32b placed cleanly below x-axis title
    badge = ("★ M32b_PlusMD5: 8-Cl 0.615 · 6-Far 0.611 · AUC₀.₁ 0.141 [McClish 0.548] · _residLen 0.609" if is_kr
             else "★ M32b_PlusMD5: 8-Cl 0.615 · 6-Far 0.611 · AUC₀.₁ 0.141 [McClish 0.548] · _residLen 0.609")
    svg.append(f'<rect x="{ml+12}" y="{mt+ph+58}" width="555" height="26" rx="13" fill="#DCFCE7" stroke="{GREEN}" stroke-width="1"/>')
    svg.append(f'<text x="{ml+289}" y="{mt+ph+75}" font-size="11.5" text-anchor="middle" font-weight="700" fill="{GREEN}">{esc(badge)}</text>')
    svg.append("</svg>")
    write_and_render(f"fig_progression_{lang}", svg)


def make_fig_immrep_tapas(lang):
    """IMMREP25 n=10,000 TAPAS ablation benchmark (exact numbers from complete_feature_ablation_summary.csv)."""
    is_kr = lang == "kr"
    rows = [
        ("ESM-2 서열 임베딩만 (288d PCA)" if is_kr else "ESM-2 Embeddings Only (288d PCA)", 0.507, 0.501, SLATE),
        ("AF3 3D 기하 피처만 (11d)" if is_kr else "AF3 Geometry Only (11d)", 0.615, 0.527, TEAL),
        ("AF3 신뢰도 피처만 (4d: pDockQ2/ipAE)" if is_kr else "AF3 Confidence Only (4d: pDockQ2/ipAE)", 0.621, 0.576, BLUE_MID),
        ("TAPAS 전체 (303d, Raw 예측)" if is_kr else "Full TAPAS (303d, Raw TabPFN)", 0.639, 0.585, ORANGE),
        ("TAPAS 전체 (+펩타이드별 정규화)" if is_kr else "Full TAPAS (+Per-Peptide Norm)", 0.697, 0.594, NAVY),
        ("TAPAS 최종 (+TCR 다양성 후처리 ★)" if is_kr else "Final TAPAS (+Postprocessing ★)", 0.706, 0.602, NAVY_DARK),
    ]
    W, H = 1200, 560
    ml, mr, mt, mb = 330, 80, 112, 65
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 0.48, 0.73

    def sx(v):
        return ml + (v - xmin) / (xmax - xmin) * pw

    svg = svg_header(W, H)
    title = ("IMMREP25 (n = 10,000) 우승 전략 TAPAS 피처 분해 결과" if is_kr
             else "IMMREP25 (n = 10,000) Benchmark: TAPAS Feature Ablation (Kim et al., 2026)")
    sub = ("미지 펩타이드 20종 × 500쌍 · 서열만으로는 0.507에 머물고, AF3 신뢰도 4d + 기하 11d가 성능 도약을 만듦 (McClish AUC₀.₁ 기준 0.50 = 무작위)"
           if is_kr else
           "20 unseen peptides × 500 pairs · Sequence embeddings alone sit at 0.507; AF3 confidence (4d) + 3D geometry (11d) drive the leap (McClish AUC₀.₁: 0.50 = random)")
    svg.append(f'<text x="36" y="40" font-size="20.5" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="36" y="65" font-size="13" fill="{MUTED}">{esc(sub)}</text>')

    svg.append(f'<rect x="{ml}" y="82" width="16" height="10" rx="2" fill="{NAVY}"/>')
    svg.append(f'<text x="{ml+22}" y="91" font-size="12.5" font-weight="600">{"전체 AUROC" if is_kr else "Overall AUROC"}</text>')
    svg.append(f'<rect x="{ml+220}" y="82" width="16" height="10" rx="2" fill="{ORANGE}"/>')
    svg.append(f'<text x="{ml+242}" y="91" font-size="12.5" font-weight="600">{"McClish AUC₀.₁ (0.50 = 무작위)" if is_kr else "McClish AUC₀.₁ (0.50 = Random)"}</text>')

    for tick in [0.50, 0.55, 0.60, 0.65, 0.70]:
        x = sx(tick)
        dash = 'stroke-dasharray="5,4"' if tick == 0.50 else ""
        stroke = RED if tick == 0.50 else GRAY_LIGHT
        svg.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="{stroke}" stroke-width="{1.5 if tick==0.5 else 1}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{mt+ph+22}" font-size="12" text-anchor="middle" fill="{MUTED}">{tick:.2f}</text>')
    svg.append(f'<text x="{sx(0.605):.1f}" y="{mt+ph+45}" font-size="13" text-anchor="middle" font-weight="700">{"성능 지표 (AUROC / McClish AUC₀.₁)" if is_kr else "Performance Score (AUROC / McClish AUC₀.₁)"}</text>')

    n = len(rows)
    rh = ph / n
    x0 = sx(xmin)
    for i, (lbl, auroc, auc01, col) in enumerate(rows):
        yc = mt + (i + 0.5) * rh
        if i == n - 1:
            svg.append(f'<rect x="28" y="{yc-rh*0.44:.1f}" width="{W-56}" height="{rh*0.88:.1f}" rx="4" fill="#EFF6FF" stroke="{NAVY}" stroke-width="1"/>')
        elif i % 2 == 0:
            svg.append(f'<rect x="28" y="{yc-rh*0.44:.1f}" width="{W-56}" height="{rh*0.88:.1f}" rx="4" fill="#F8FAFC"/>')

        svg.append(f'<text x="{ml-14}" y="{yc+5:.1f}" font-size="13" text-anchor="end" font-weight="{"700" if i==n-1 else "500"}">{esc(lbl)}</text>')
        w1 = max(2, sx(auroc) - x0)
        w2 = max(2, sx(auc01) - x0)
        svg.append(f'<rect x="{x0:.1f}" y="{yc-13:.1f}" width="{w1:.1f}" height="12" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{x0+w1+7:.1f}" y="{yc-2.5:.1f}" font-size="12" font-weight="700" fill="{col}">{auroc:.3f}</text>')
        svg.append(f'<rect x="{x0:.1f}" y="{yc+2:.1f}" width="{w2:.1f}" height="11" rx="2" fill="{ORANGE}"/>')
        svg.append(f'<text x="{x0+w2+7:.1f}" y="{yc+12:.1f}" font-size="11.5" font-weight="700" fill="{ORANGE}">{auc01:.3f}</text>')

    svg.append("</svg>")
    write_and_render(f"fig_immrep_tapas_{lang}", svg)


def make_fig_boltz_overconf(lang):
    """Verify Boltz-2 confidence saturation on 5K Pos vs Within-Neg, contrasted with 5-seed ensemble geometry."""
    is_kr = lang == "kr"
    sys.path.insert(0, f"{ROOT}/src")
    from m23_stage1_eval import IDX_5K
    idx = pd.read_csv(IDX_5K)
    t5 = pd.read_csv(f"{ROOT}/data/processed/tapas_iface_features_5k.csv")
    m = idx.merge(t5, on="complex_id", how="inner")
    pos = m[m["label"] == 1]
    wneg = m[(m["label"] == 0) & (m["neg_type"] == "within")]

    metrics = [
        ("avgipae_pmhc", "평균 ipAE (pMHC)" if is_kr else "avgipae (pMHC)"),
        ("pDockQ2_pMHC", "pDockQ2 (pMHC-TCR)" if is_kr else "pDockQ2 (pMHC-TCR)"),
        ("pDockQ2_TCR", "pDockQ2 (CDR-TCR)" if is_kr else "pDockQ2 (CDR-TCR)"),
    ]
    cols_map = {
        "avgipae_pmhc": "tapas_best_avgipae_pmhc",
        "pDockQ2_pMHC": "tapas_best_pdockq2_pmhc",
        "pDockQ2_TCR": "tapas_best_pdockq2_tcr",
    }
    stats = []
    for k, lbl in metrics:
        c = cols_map[k]
        p = pos[c].dropna()
        w = wneg[c].dropna()
        stats.append((lbl, p.quantile(0.25), p.median(), p.quantile(0.75), w.quantile(0.25), w.median(), w.quantile(0.75)))

    W, H = 1280, 560
    svg = svg_header(W, H)
    title = ("왜 단일 Boltz-2 신뢰도는 실패하고, 5-시드 앙상블 기하는 작동하는가" if is_kr
             else "Why Single-Best Boltz-2 Confidence Saturates — and How 5-Seed Geometry Rescues It")
    sub = ("동일 VDJdb 5K 코호트 실측 · Boltz-2는 동일 HLA 내 양성/음성 모두 0.83~0.99로 과신하지만, 5개 시드 최소 각도·접촉·물리 요동은 차이를 분리"
           if is_kr else
           "Measured on 5K VDJdb cohort · Boltz-2 assigns 0.83–0.99 confidence to both Pos & Within-HLA Neg; 5-seed ensemble geometry/physics recovers signal")
    svg.append(f'<text x="36" y="40" font-size="20.5" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="36" y="65" font-size="13" fill="{MUTED}">{esc(sub)}</text>')

    # Left panel: Boltz-2 saturation (IQR box + median bars)
    svg.append(f'<rect x="36" y="88" width="585" height="440" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    ltitle = "① Boltz-2 신뢰도 포화 (단일 최상위 모델 기준)" if is_kr else "1. Boltz-2 Confidence Saturation (Best-Seed Score)"
    svg.append(f'<text x="58" y="118" font-size="15.5" font-weight="700" fill="{RED}">{esc(ltitle)}</text>')
    svg.append(f'<rect x="58" y="132" width="14" height="10" rx="2" fill="{GREEN}"/>')
    svg.append(f'<text x="78" y="141" font-size="12" font-weight="600">{"양성 (Activated)" if is_kr else "Positive (Activated)"}</text>')
    svg.append(f'<rect x="235" y="132" width="14" height="10" rx="2" fill="{SLATE}"/>')
    svg.append(f'<text x="255" y="141" font-size="12" font-weight="600">{"동일 HLA 음성 (Within-Neg)" if is_kr else "Within-HLA Negative"}</text>')

    l_x0, l_pw = 165, 420
    l_mt, l_ph = 165, 310
    for tk in [0.4, 0.6, 0.8, 1.0]:
        x = l_x0 + (tk - 0.35) / 0.68 * l_pw
        svg.append(f'<line x1="{x:.1f}" y1="{l_mt}" x2="{x:.1f}" y2="{l_mt+l_ph}" stroke="{GRAY_LIGHT}" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{l_mt+l_ph+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tk:.1f}</text>')
    svg.append(f'<text x="{l_x0+l_pw*0.5:.1f}" y="{l_mt+l_ph+42}" font-size="12" text-anchor="middle" font-weight="600">{"단일 구조 신뢰도 (중앙값 & IQR)" if is_kr else "Single-Structure Confidence (Median & IQR)"}</text>')

    def lsx(v):
        return l_x0 + (v - 0.35) / 0.68 * l_pw

    for i, (lbl, pq25, pmed, pq75, wq25, wmed, wq75) in enumerate(stats):
        yc = l_mt + (i + 0.5) * (l_ph / 3.0)
        svg.append(f'<text x="{l_x0-12}" y="{yc+4:.1f}" font-size="12.5" text-anchor="end" font-weight="600">{esc(lbl)}</text>')
        # Pos IQR bar + median dot
        svg.append(f'<rect x="{lsx(pq25):.1f}" y="{yc-18:.1f}" width="{max(3, lsx(pq75)-lsx(pq25)):.1f}" height="12" rx="3" fill="#BBF7D0" stroke="{GREEN}" stroke-width="1.2"/>')
        svg.append(f'<circle cx="{lsx(pmed):.1f}" cy="{yc-12:.1f}" r="5" fill="{GREEN}"/>')
        svg.append(f'<text x="{lsx(pq75)+6:.1f}" y="{yc-8:.1f}" font-size="11" font-weight="700" fill="{GREEN}">{pmed:.3f}</text>')
        # WNeg IQR bar + median dot
        svg.append(f'<rect x="{lsx(wq25):.1f}" y="{yc+4:.1f}" width="{max(3, lsx(wq75)-lsx(wq25)):.1f}" height="12" rx="3" fill="#CBD5E1" stroke="{SLATE}" stroke-width="1.2"/>')
        svg.append(f'<circle cx="{lsx(wmed):.1f}" cy="{yc+10:.1f}" r="5" fill="{SLATE}"/>')
        svg.append(f'<text x="{lsx(wq75)+6:.1f}" y="{yc+14:.1f}" font-size="11" font-weight="700" fill="{SLATE}">{wmed:.3f}</text>')

    # Right panel: Model performance comparison (Boltz-2 Conf4 vs Geom11 vs 5-Seed + M31)
    svg.append(f'<rect x="642" y="88" width="602" height="440" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    rtitle = "② 해결책: 5-시드 앙상블 기하 + 계면 물리 (5K 테스트)" if is_kr else "2. Rescue: 5-Seed Ensemble Geometry + Physics (5K Test)"
    svg.append(f'<text x="664" y="118" font-size="15.5" font-weight="700" fill="{NAVY_DARK}">{esc(rtitle)}</text>')

    r_rows = [
        ("TAPAS 신뢰도 4d만 (단일 시드)" if is_kr else "TAPAS Conf4 Only (Best Seed)", 0.499, 0.044, RED),
        ("TAPAS 기하 11d만 (단일 시드)" if is_kr else "TAPAS Geom11 Only (Best Seed)", 0.460, 0.053, RED),
        ("TAPAS 5-시드 전체 (164d)" if is_kr else "TAPAS 5-Seed Ensemble (164d)", 0.595, 0.121, TEAL),
        ("물리·전단 114d (M29b)" if is_kr else "Physics & Shear 114d (M29b)", 0.611, 0.129, NAVY),
        ("M31 결합 모델 ★ (126d)" if is_kr else "Combined M31 ★ (126d)", 0.613, 0.154, NAVY_DARK),
    ]
    r_x0, r_pw = 855, 295
    r_mt, r_ph = 165, 290
    badge_cx = 1196

    def rsx(v):
        return r_x0 + (v - 0.42) / 0.22 * r_pw

    for tk in [0.45, 0.50, 0.55, 0.60]:
        x = rsx(tk)
        dash = 'stroke-dasharray="5,4"' if tk == 0.50 else ""
        sc = RED if tk == 0.50 else GRAY_LIGHT
        svg.append(f'<line x1="{x:.1f}" y1="{r_mt}" x2="{x:.1f}" y2="{r_mt+r_ph}" stroke="{sc}" stroke-width="{1.5 if tk==0.5 else 1}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{r_mt+r_ph+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tk:.2f}</text>')
    svg.append(f'<text x="{badge_cx}" y="{r_mt-6}" font-size="11.5" text-anchor="middle" font-weight="700" fill="{ORANGE}">Raw AUC₀.₁</text>')
    svg.append(f'<text x="{r_x0+r_pw*0.5:.1f}" y="{r_mt+r_ph+42}" font-size="12" text-anchor="middle" font-weight="600">{"8-클러스터 Macro AUROC" if is_kr else "8-Cluster Macro AUROC"}</text>')

    for i, (lbl, auroc, auc01, col) in enumerate(r_rows):
        yc = r_mt + (i + 0.5) * (r_ph / len(r_rows))
        svg.append(f'<text x="{r_x0-10}" y="{yc+4:.1f}" font-size="12" text-anchor="end" font-weight="{"700" if i==len(r_rows)-1 else "500"}">{esc(lbl)}</text>')
        bx = rsx(0.42)
        bw = max(4, rsx(auroc) - bx)
        svg.append(f'<rect x="{bx:.1f}" y="{yc-10:.1f}" width="{bw:.1f}" height="20" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{bx+bw+6:.1f}" y="{yc+4:.1f}" font-size="12" font-weight="700" fill="{col}">{auroc:.3f}</text>')
        # AUC0.1 badge in dedicated column on right
        svg.append(f'<rect x="{badge_cx-30}" y="{yc-10:.1f}" width="60" height="20" rx="10" fill="#FEF3C7"/>')
        svg.append(f'<text x="{badge_cx}" y="{yc+4:.1f}" font-size="11" text-anchor="middle" font-weight="700" fill="{ORANGE}">{auc01:.3f}</text>')

    note = ("※ 핵심 시사점: AF3/Protenix2로 예측기 교체 시 신뢰도 신호 자체가 되살아날 잠재력 큼" if is_kr
            else "※ Takeaway: AF3/Protenix2 can restore calibrated confidence while keeping 5-seed gains")
    svg.append(f'<text x="660" y="514" font-size="11.2" font-weight="700" fill="{ORANGE}">{esc(note)}</text>')
    svg.append("</svg>")
    write_and_render(f"fig_boltz_overconf_{lang}", svg)


def make_fig_smd_compare(lang):
    """Exact 6BJ3 (Slip) vs 6BJ8 (Catch) 10 ns smd_cv force-time trace + 6BJ3 4.53 nm domain extension breakdown."""
    is_kr = lang == "kr"
    data = {}
    for name in ["6bj3", "6bj8"]:
        pf = np.loadtxt(f"{ROOT}/data/md_sibener_2018/sys_{name}/smd_cv_pullf.xvg", comments=["#", "@"])
        px = np.loadtxt(f"{ROOT}/data/md_sibener_2018/sys_{name}/smd_cv_pullx.xvg", comments=["#", "@"])
        t_ns = pf[:, 0] / 1000.0
        f_pn = pf[:, 1] / 0.602214
        # 20 ps moving average (200 steps @ 0.1 ps), stride=80 (8 ps) so peak 634 pN sits right on the plotted curve
        k = 200
        sm = np.convolve(f_pn, np.ones(k) / k, mode="same")
        step = 80
        t_ds = t_ns[::step]
        f_ds = sm[::step]
        peak_sm_idx = int(np.argmax(sm))
        ds_peak_idx = int(np.argmax(f_ds))
        work = float(np.trapezoid(pf[:, 1], px[:, 1] - px[0, 1])) if hasattr(np, "trapezoid") else float(np.trapz(pf[:, 1], px[:, 1] - px[0, 1]))
        data[name] = {
            "t": t_ds,
            "f": f_ds,
            "peak_raw": float(f_pn.max()),
            "peak_sm": float(sm.max()),
            "t_peak": float(t_ns[np.argmax(sm)]),
            "work": work,
            "z0": float(px[0, 1]),
        }

    W, H = 1280, 560
    svg = svg_header(W, H)
    title = ("GROMACS 10 ns 정속 당김(SMD) 실측: 6BJ3(Slip) vs 6BJ8(Catch)" if is_kr
             else "GROMACS 10 ns Constant-Velocity SMD (0.5 nm/ns): 6BJ3 vs 6BJ8")
    sub = ("Sibener et al. (2018) 대표 시스템을 데스크톱·ada 클러스터 GPU에서 직접 시뮬레이션한 힘-시간 곡선 (20 ps 이동평균) 및 6BJ3 도메인별 연신 분해"
           if is_kr else
           "Direct force–time curves (20 ps moving avg) measured in our explicit-solvent GROMACS runs + 6BJ3 4.53 nm extension breakdown")
    svg.append(f'<text x="36" y="40" font-size="20.5" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="36" y="65" font-size="13" fill="{MUTED}">{esc(sub)}</text>')

    # Left panel: Force vs Time curve
    lx, ly, lw, lh = 105, 110, 650, 340
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FCFDFE" stroke="{BORDER}"/>')

    def sx(t):
        return lx + (t / 10.0) * lw

    def sy(f):
        return ly + lh - (f / 720.0) * lh

    for ft in [0, 150, 300, 450, 600]:
        y = sy(ft)
        svg.append(f'<line x1="{lx}" y1="{y:.1f}" x2="{lx+lw}" y2="{y:.1f}" stroke="{GRAY_LIGHT}" stroke-width="1"/>')
        svg.append(f'<text x="{lx-10}" y="{y+4:.1f}" font-size="11.5" text-anchor="end" fill="{MUTED}">{ft}</text>')
    for tt in [0, 2, 4, 6, 8, 10]:
        x = sx(tt)
        svg.append(f'<line x1="{x:.1f}" y1="{ly}" x2="{x:.1f}" y2="{ly+lh}" stroke="{GRAY_LIGHT}" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{ly+lh+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tt} ns</text>')

    svg.append(f'<text x="{lx+lw*0.5:.1f}" y="{ly+lh+46}" font-size="13" text-anchor="middle" font-weight="700">{"당김 시간 (ns, 속도 0.5 nm/ns)" if is_kr else "Pulling Time (ns, velocity = 0.5 nm/ns)"}</text>')
    svg.append(f'<text x="42" y="{ly+lh*0.5:.1f}" font-size="13" text-anchor="middle" font-weight="700" transform="rotate(-90 42 {ly+lh*0.5:.1f})">{"당김 힘 (pN)" if is_kr else "Pulling Force (pN)"}</text>')

    for name, col, label in [
        ("6bj8", TEAL, f"6BJ8 (Catch-bond mutant · z0={data['6bj8']['z0']:.2f} nm, Work={data['6bj8']['work']:.0f} kJ/mol)"),
        ("6bj3", RED, f"6BJ3 (Slip WT · Peak {data['6bj3']['peak_sm']:.0f} pN @ {data['6bj3']['t_peak']:.1f} ns, Work={data['6bj3']['work']:.0f} kJ/mol)"),
    ]:
        pts = " ".join(f"{sx(t):.1f},{sy(max(0.0, f)):.1f}" for t, f in zip(data[name]["t"], data[name]["f"]))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round"/>')

    # Legend inside top-left, cleanly ending before t=6.01ns (x=495.6)
    svg.append(f'<rect x="{lx+12}" y="{ly+10}" width="372" height="50" rx="6" fill="#FFFFFF" fill-opacity="0.95" stroke="{BORDER}"/>')
    svg.append(f'<line x1="{lx+20}" y1="{ly+27}" x2="{lx+42}" y2="{ly+27}" stroke="{RED}" stroke-width="3"/>')
    svg.append(f'<text x="{lx+48}" y="{ly+31}" font-size="10.4" font-weight="700" fill="{RED}">6BJ3: {data["6bj3"]["peak_sm"]:.0f} pN @ {data["6bj3"]["t_peak"]:.2f} ns · W={data["6bj3"]["work"]:.0f} kJ/mol</text>')
    svg.append(f'<line x1="{lx+20}" y1="{ly+46}" x2="{lx+42}" y2="{ly+46}" stroke="{TEAL}" stroke-width="3"/>')
    svg.append(f'<text x="{lx+48}" y="{ly+50}" font-size="10.4" font-weight="700" fill="{TEAL}">6BJ8: {data["6bj8"]["peak_sm"]:.0f} pN @ {data["6bj8"]["t_peak"]:.2f} ns · W={data["6bj8"]["work"]:.0f} kJ/mol</text>')

    # Callout for 6BJ3 alpha-peel placed cleanly in upper-right clear zone
    px_pk, py_pk = sx(data["6bj3"]["t_peak"]), sy(data["6bj3"]["peak_sm"])
    svg.append(f'<circle cx="{px_pk:.1f}" cy="{py_pk:.1f}" r="5.5" fill="{RED}" stroke="#FFFFFF" stroke-width="1.5"/>')
    svg.append(f'<line x1="{px_pk+4:.1f}" y1="{py_pk-4:.1f}" x2="{px_pk+28:.1f}" y2="{py_pk-22:.1f}" stroke="{RED}" stroke-width="1.3"/>')
    pk_lbl = "TCRα 먼저 박리 → CDR3β 경첩 버팀" if is_kr else "TCRα peels first; CDR3β hinge holds"
    svg.append(f'<text x="{px_pk+32:.1f}" y="{py_pk-24:.1f}" font-size="11.2" text-anchor="start" font-weight="700" fill="{RED}">{esc(pk_lbl)}</text>')

    # Right panel: 6BJ3 4.53 nm extension decomposition + honest 6BJ8 caveat box
    rx, ry, rw, rh = 790, 110, 454, 340
    svg.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    rtitle = "6BJ3 총 4.53 nm 변형 분해 & 물리적 해석" if is_kr else "6BJ3 Extension Breakdown (4.53 nm) & MD Caveat"
    svg.append(f'<text x="{rx+18}" y="{ry+28}" font-size="15" font-weight="700" fill="{NAVY_DARK}">{esc(rtitle)}</text>')

    segs = [
        ("계면(TCR–pMHC) 실제 분리" if is_kr else "Actual Interface Gap (TCR–pMHC)", 1.75, RED),
        ("TCR 내부 V–C 도메인 연신" if is_kr else "TCR V–C Ectodomain Extension", 1.29, ORANGE),
        ("pMHC α3/β2m 부양 (Lift)" if is_kr else "pMHC Floor Lift (α3/β2m Tilt)", 1.14, NAVY),
        ("잔여 도메인 재배향" if is_kr else "Residual Domain Reorientation", 0.35, SLATE),
    ]
    bx0 = rx + 22
    bw_tot = rw - 44
    # Stacked horizontal bar
    cur_x = bx0
    for lbl, val, col in segs:
        sw_b = (val / 4.53) * bw_tot
        svg.append(f'<rect x="{cur_x:.1f}" y="{ry+50}" width="{sw_b:.1f}" height="32" fill="{col}"/>')
        if val >= 0.9:
            svg.append(f'<text x="{cur_x+sw_b*0.5:.1f}" y="{ry+71}" font-size="12" text-anchor="middle" font-weight="700" fill="#FFFFFF">+{val:.2f} nm</text>')
        cur_x += sw_b

    # Individual legend rows
    for i, (lbl, val, col) in enumerate(segs):
        yy = ry + 105 + i * 28
        svg.append(f'<rect x="{bx0}" y="{yy-10}" width="13" height="13" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{bx0+20}" y="{yy+1}" font-size="12" font-weight="600">{esc(lbl)}: +{val:.2f} nm ({val/4.53*100:.0f}%)</text>')

    # Caveat box for 6BJ8 initial tilt + next MD actions
    svg.append(f'<rect x="{bx0}" y="{ry+222}" width="{bw_tot}" height="104" rx="6" fill="#FEF3C7" stroke="{ORANGE}" stroke-width="1.2"/>')
    if is_kr:
        c1 = "정직한 MD 해석 주의 (6BJ8 1차 실행)"
        c2 = "• 무구속 20 ns 평형화 중 복합체가 누워 초기 거리 8.06 nm로 감소"
        c3 = "  (6BJ3 10.47 nm 대비 지렛대 각도가 달라 피크 힘 직접 비교 불가)"
        c4 = "• 그럼에도 극성 접촉(Pep-TCR 10→11, MHC-TCR 18→23) 10 ns 유지"
        c5 = "• 후속: pMHC 각도 구속 평형화 + 정힘(50/200 pN) 수명 분포 3반복"
    else:
        c1 = "Honest MD Caveat (6BJ8 1st Replica)"
        c2 = "• 20 ns unrestrained eq tilted 6BJ8 (z0: 11.03→8.06 nm vs 10.47),"
        c3 = "  changing lever-arm angle so peak force is not 1:1 comparable."
        c4 = "• Polar contacts still held (10→11 Pep, 18→23 MHC) over 10 ns."
        c5 = "• Next: flat-bottom angle restraint + constant-force replicas."
    for k, ln in enumerate([c1, c2, c3, c4, c5]):
        svg.append(f'<text x="{bx0+10}" y="{ry+240+k*17}" font-size="{11.3 if k==0 else 10.2}" font-weight="{"700" if k==0 else "400"}" fill="{TEXT}">{esc(ln)}</text>')

    svg.append("</svg>")
    write_and_render(f"fig_smd_compare_{lang}", svg)


def make_fig_strategy_pipeline(lang):
    """Two-Stage Competition Playbook, 2x2 layout for legibility."""
    is_kr = lang == "kr"
    W, H = 1180, 905
    svg = svg_header(W, H)
    title = ("CASP-DREAM TAP 실전 2단계 예측 전략 아키텍처(초안)" if is_kr
             else "Draft Two-Stage Architecture for CASP-DREAM TAP")
    sub = ("결합 여부(1단계)와 활성화 민감도(2단계)를 분리하고, 예측기 신뢰도 보정과 5-시드 앙상블 기하를 결합"
           if is_kr else
           "Decouple Stage-1 binding from Stage-2 activation using calibrated cofolding + 5-seed interface physics")
    svg.append(f'<text x="30" y="44" font-size="29" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="30" y="76" font-size="18" fill="{MUTED}">{esc(sub)}</text>')

    BW, BH = 545, 320
    R1Y, R2Y = 105, 490
    C1X, C2X = 30, 605

    boxes = [
        (C1X, R1Y, "#EFF6FF", NAVY,
         "입력: 4-체인 복합체" if is_kr else "Input: 4-Chain Complex",
         [
             "• TCRα · TCRβ (가변 도메인만)" if is_kr else "• TCRα · TCRβ (V domain only)",
             "• 펩타이드 + HLA Class I + β2m" if is_kr else "• Peptide + HLA Class I + β2m",
             "• 필수 위생 검사 (누수 차단):" if is_kr else "• Mandatory Hygiene Guards:",
             "  - 스캐폴드/V-gene 단독 신호 배제" if is_kr else "  - Drop scaffold / V-gene shortcuts",
             "  - CDR3 길이 편향 잔차 검증" if is_kr else "  - Audit via CDR3-length residual",
             "  - Within-HLA 비교군 우선 평가" if is_kr else "  - Train/eval on Within-HLA pairs",
         ]),
        (C2X, R1Y, "#ECFDF5", TEAL,
         "1단계: 공동접힘 + 결합 필터" if is_kr else "Stage 1: Cofolding + Binding Gate",
         [
             "• 5-시드 구조 생성기 비교/전환:" if is_kr else "• 5-Seed Multi-Predictor Cofolding:",
             "  - AlphaFold 3 (MMseqs2 MSA)" if is_kr else "  - AlphaFold 3 (fast MMseqs2 MSA)",
             "  - Boltz-2 (HLA-only 5-시드)" if is_kr else "  - Boltz-2 (keep HLA-only 5-seed)",
             "• TAPAS 핵심 결합 신호 (4d+11d):" if is_kr else "• Calibrated Binding Features:",
             "  - pDockQ2 (pMHC/TCR), avgipAE" if is_kr else "  - pDockQ2 (pMHC/TCR), avgipAE",
             "  - 고신뢰 접촉 비율 (pLDDT≥70)" if is_kr else "  - Confident 5Å contacts (PAE≤10)",
         ]),
        (C1X, R2Y, "#FFF7ED", ORANGE,
         "2단계: 기계적 활성화 특징" if is_kr else "Stage 2: Activation Physics (5-Seed)",
         [
             "• 3D 계면 기하 & 각도 불변량:" if is_kr else "• 3D Interface Geometry & Min-Pool:",
             "  - min(TCR–펩타이드 도킹 각도)" if is_kr else "  - min(TCR-over-peptide angle)",
             "  - ΔSASA · 수소결합 · 염다리" if is_kr else "  - ΔSASA / H-bonds / salt bridges",
             "• 동역학 & 알로스테리 반응:" if is_kr else "• Dynamics & Allosteric Stiffening:",
             "  - NMA V–C 힌지 강성도 & 모드" if is_kr else "  - ENM/NMA V–C hinge stiffening",
             "  - MD 기반 전단 비대칭 (α vs β)" if is_kr else "  - α-peel vs β-hinge load metrics",
         ]),
        (C2X, R2Y, "#F5F3FF", PURPLE,
         "학습·검증 & 앙상블 출력" if is_kr else "Training & Submission Head",
         [
             "• 목적함수:" if is_kr else "• Learning Objective:",
             "  - Within-HLA 순위 / 차분 손실" if is_kr else "  - Within-HLA TopPush / Diff loss",
             "  - TabPFN + 정규화 선형 블렌딩" if is_kr else "  - TabPFN + Regularized Linear",
             "• 누수 없는 교차검증:" if is_kr else "• Leakage-Free Validation:",
             "  - 펩타이드 클러스터 · 6-Far 분리" if is_kr else "  - Cluster- & 6-Far split",
             "  - Raw + McClish AUC₀.₁ 동시 추적" if is_kr else "  - Track AUROC + McClish AUC₀.₁",
         ]),
    ]

    for (bx, by, bg, bc, btitle, lines) in boxes:
        svg.append(f'<rect x="{bx}" y="{by}" width="{BW}" height="{BH}" rx="10" fill="{bg}" stroke="{bc}" stroke-width="2"/>')
        svg.append(f'<rect x="{bx}" y="{by}" width="{BW}" height="46" rx="10" fill="{bc}"/>')
        svg.append(f'<text x="{bx+BW*0.5:.1f}" y="{by+31}" font-size="23" text-anchor="middle" font-weight="700" fill="#FFFFFF">{esc(btitle)}</text>')
        for j, ln in enumerate(lines):
            fw = "700" if ln.startswith("•") else "400"
            svg.append(f'<text x="{bx+18}" y="{by+85+j*42}" font-size="20" font-weight="{fw}" fill="{TEXT}">{esc(ln)}</text>')

    # arrows: row1 left->right, wrap down, row2 left->right
    for ay in (R1Y + BH * 0.5, R2Y + BH * 0.5):
        svg.append(f'<line x1="{C1X+BW+6}" y1="{ay}" x2="{C2X-10}" y2="{ay}" stroke="{TEXT}" stroke-width="3"/>')
        svg.append(f'<polygon points="{C2X-6},{ay} {C2X-18},{ay-8} {C2X-18},{ay+8}" fill="{TEXT}"/>')
    ex, sx_ = C2X + BW * 0.5, C1X + BW * 0.5
    svg.append(f'<polyline points="{ex},{R1Y+BH+6} {ex},{R1Y+BH+32} {sx_},{R1Y+BH+32} {sx_},{R2Y-14}" '
               f'fill="none" stroke="{TEXT}" stroke-width="3"/>')
    svg.append(f'<polygon points="{sx_},{R2Y-6} {sx_-8},{R2Y-18} {sx_+8},{R2Y-18}" fill="{TEXT}"/>')

    foot = (["현 상태: 1단계 다엔진 합의는 코호트 간에 엇갈립니다 (VDJdb +0.047 / IMMREP25 \u22120.006).",
             "2단계는 활성화 라벨로 한 번도 검증된 적이 없고, 단건 제출 보정은 아직 구현되지 않았습니다."]
            if is_kr else
            ["Status: the Stage-1 multi-engine gain splits across cohorts (VDJdb +0.047 / IMMREP25 \u22120.006).",
             "Stage 2 has never been scored against activation labels; single-sample calibration is not implemented."])
    svg.append(f'<rect x="30" y="832" width="1120" height="58" rx="8" fill="#FEF2F2" stroke="{RED}" stroke-width="1.4"/>')
    for k, ln in enumerate(foot):
        svg.append(f'<text x="590" y="{855+k*24}" font-size="19" text-anchor="middle" font-weight="700" fill="{RED}">{esc(ln)}</text>')
    svg.append("</svg>")
    write_and_render(f"fig_strategy_pipeline_{lang}", svg)


def make_fig_strategy_map(lang):
    """Compact 4-stage map for the executive summary, tagged by evidence status."""
    is_kr = lang == "kr"
    W, H = 980, 316
    svg = svg_header(W, H)
    title = ("지금 만들려는 것 --- 그리고 각 단계가 어디까지 근거를 갖고 있는가".replace("---", "—") if is_kr
             else "What We Are Building — and How Far Each Stage Is Actually Supported")
    svg.append(f'<text x="18" y="27" font-size="22" font-weight="700">{esc(title)}</text>')

    BY, BW, BH = 46, 218, 206
    XS = [18, 260, 502, 744]
    cells = [
        (NAVY, "#EFF6FF",
         "입력 · 위생검사" if is_kr else "Input · Guards",
         ["길이·스캐폴드" if is_kr else "Length / scaffold", "누수 차단 절차" if is_kr else "leakage guards"],
         GREEN, "직접 측정" if is_kr else "Measured",
         ["CDR3α 길이만 0.622" if is_kr else "CDR3α length alone 0.622",
          "스캐폴드 CV 0.700" if is_kr else "scaffold-only CV 0.700"]),
        (TEAL, "#ECFDF5",
         "1단계 · 3엔진 합의" if is_kr else "Stage 1 · 3-Engine",
         ["엔진 3종 점수를" if is_kr else "Equal-weight rank", "등가중 순위 평균" if is_kr else "mean of 3 engines"],
         ORANGE, "코호트 간 상충" if is_kr else "Cohorts disagree",
         ["VDJdb +0.047" if is_kr else "VDJdb +0.047",
          "IMMREP25 −0.006" if is_kr else "IMMREP25 −0.006"]),
        (ORANGE, "#FFF7ED",
         "2단계 · 활성화 헤드" if is_kr else "Stage 2 · Activation",
         ["계면 기하·전단 +" if is_kr else "Interface physics +", "Within-HLA 차분" if is_kr else "Within-HLA diff"],
         RED, "미검증" if is_kr else "Unvalidated",
         ["활성화 라벨로" if is_kr else "never scored against", "채점한 적 0회" if is_kr else "activation labels"]),
        (PURPLE, "#F5F3FF",
         "제출 · 출력" if is_kr else "Submission",
         ["순위 평균 →" if is_kr else "Rank mean →", "확률값 제출" if is_kr else "probability per row"],
         RED, "미구현" if is_kr else "Not implemented",
         ["단건(single-sample)" if is_kr else "single-sample", "보정이 아직 없음" if is_kr else "calibration missing"]),
    ]

    for i, (bc, bg, name, desc, sc, stat, note) in enumerate(cells):
        bx = XS[i]
        svg.append(f'<rect x="{bx}" y="{BY}" width="{BW}" height="{BH}" rx="9" fill="{bg}" stroke="{bc}" stroke-width="1.8"/>')
        svg.append(f'<rect x="{bx}" y="{BY}" width="{BW}" height="34" rx="9" fill="{bc}"/>')
        svg.append(f'<text x="{bx+BW*0.5:.1f}" y="{BY+23}" font-size="16.5" text-anchor="middle" font-weight="700" fill="#FFFFFF">{esc(name)}</text>')
        for j, ln in enumerate(desc):
            svg.append(f'<text x="{bx+BW*0.5:.1f}" y="{BY+56+j*21}" font-size="16" text-anchor="middle" fill="{TEXT}">{esc(ln)}</text>')
        svg.append(f'<rect x="{bx+14}" y="{BY+110}" width="{BW-28}" height="30" rx="15" fill="{sc}"/>')
        svg.append(f'<text x="{bx+BW*0.5:.1f}" y="{BY+131}" font-size="16" text-anchor="middle" font-weight="700" fill="#FFFFFF">{esc(stat)}</text>')
        for j, ln in enumerate(note):
            svg.append(f'<text x="{bx+BW*0.5:.1f}" y="{BY+162+j*20}" font-size="14.5" text-anchor="middle" fill="{MUTED}">{esc(ln)}</text>')
        if i < 3:
            ay = BY + 100
            svg.append(f'<polygon points="{bx+BW+21},{ay} {bx+BW+5},{ay-9} {bx+BW+5},{ay+9}" fill="{SLATE}"/>')

    leg = ([("근거 있음 (직접 측정)", GREEN),
            ("상충 \u2014 미해결", ORANGE),
            ("미검증 \u00b7 미구현 (설계만)", RED)] if is_kr else
           [("Supported (measured)", GREEN),
            ("Conflicting \u2014 unresolved", ORANGE),
            ("Unvalidated / not implemented", RED)])
    lbl = "근거 상태:" if is_kr else "Evidence status:"
    svg.append(f'<text x="18" y="{H-20}" font-size="15" font-weight="700" fill="{TEXT}">{esc(lbl)}</text>')
    lx = 18 + int(len(lbl) * (14.5 if is_kr else 8.4)) + 16
    for txt, col in leg:
        svg.append(f'<rect x="{lx}" y="{H-32}" width="13" height="13" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lx+19}" y="{H-20}" font-size="15" fill="{MUTED}">{esc(txt)}</text>')
        lx += 19 + int(len(txt) * (14.2 if is_kr else 8.3)) + 22
    svg.append("</svg>")
    write_and_render(f"fig_strategy_map_{lang}", svg)


def make_fig_engine_4way(lang):
    """4-Way Engine & MSA Consistency + Cross-Model Stack Proof (vdjdb_af3_100, n=100 pairs)."""
    is_kr = lang == "kr"
    W, H = 1280, 560
    svg = svg_header(W, H)
    title = ("Co-folding 예측기 × MSA 4종 교차 비교 및 앙상블 시너지 (vdjdb_af3_100, n = 100쌍)" if is_kr
             else "4-Way Cofolding × MSA Consistency & Cross-Engine Stacking (vdjdb_af3_100, n = 100 Pairs)")
    sub = ("4개 미지 펩타이드(40 Pos vs 60 Within-HLA Neg) 검증 · Boltz-2(HLA-only)의 강제 도킹 기하와 AF3(MMseqs2)의 교정된 신뢰도가 서로 보완적 시너지 입증"
           if is_kr else
           "4 unseen peptides (40 Pos vs 60 Within-HLA Neg) · Forced docking in Boltz-2 (HLA-only) and calibrated confidence in AF3 (MMseqs2) are complementary")
    svg.append(f'<text x="36" y="40" font-size="20" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="36" y="65" font-size="13" fill="{MUTED}">{esc(sub)}</text>')

    # Left panel: Model/Stack AUROC comparison
    svg.append(f'<rect x="36" y="88" width="690" height="440" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    ltitle = "① 엔진·MSA별 Macro 4p AUROC (주황 원: 길이통제 _residLen)" if is_kr else "1. Macro 4p AUROC Across Regimes (Orange Dot: _residLen)"
    svg.append(f'<text x="58" y="118" font-size="15" font-weight="700" fill="{NAVY_DARK}">{esc(ltitle)}</text>')

    l_rows = [
        ("Boltz-2 Full MMseqs2 (0-Shot 4Conf)" if is_kr else "Boltz-2 Full MMseqs2 (0-Shot 4Conf)", 0.451, 0.453, RED),
        ("AF3 Jackhmmer + Tmpl (2.5h MSA)" if is_kr else "AF3 Jackhmmer + Tmpl (2.5h MSA)", 0.508, 0.498, RED),
        ("STACK: Boltz2_M32b + Boltz2_FullMSA" if is_kr else "STACK: Boltz2_M32b + Boltz2_FullMSA", 0.512, 0.527, ORANGE),
        ("AF3 MMseqs2 (3m MSA, No Tmpl)" if is_kr else "AF3 MMseqs2 (3m MSA, No Tmpl)", 0.557, 0.536, TEAL),
        ("Boltz-2 HLA-only M32b (Train3142)" if is_kr else "Boltz-2 HLA-only M32b (Train3142)", 0.587, 0.597, NAVY),
        ("STACK: Boltz2_M32b + AF3_MMseqs2 ★" if is_kr else "STACK: Boltz2_M32b + AF3_MMseqs2 ★", 0.610, 0.613, NAVY_DARK),
    ]
    lx0, lpw, lmt, lph = 315, 325, 148, 320
    xmin, xmax = 0.42, 0.64

    def lsx(v):
        return lx0 + (v - xmin) / (xmax - xmin) * lpw

    for tk in [0.45, 0.50, 0.55, 0.60]:
        x = lsx(tk)
        dash = 'stroke-dasharray="5,4"' if tk == 0.50 else ""
        sc = RED if tk == 0.50 else GRAY_LIGHT
        svg.append(f'<line x1="{x:.1f}" y1="{lmt}" x2="{x:.1f}" y2="{lmt+lph}" stroke="{sc}" stroke-width="{1.5 if tk==0.5 else 1}" {dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{lmt+lph+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tk:.2f}</text>')
    svg.append(f'<text x="{lx0+lpw*0.5:.1f}" y="{lmt+lph+42}" font-size="12" text-anchor="middle" font-weight="600">{"4종 펩타이드 Macro AUROC (100쌍 파일럿)" if is_kr else "4-Peptide Macro AUROC (100-Pair Pilot)"}</text>')

    for i, (lbl, auc, res, col) in enumerate(l_rows):
        yc = lmt + (i + 0.5) * (lph / len(l_rows))
        if i == len(l_rows) - 1:
            svg.append(f'<rect x="50" y="{yc-22:.1f}" width="662" height="44" rx="5" fill="#EFF6FF" stroke="{NAVY}" stroke-width="1"/>')
        svg.append(f'<text x="{lx0-10}" y="{yc+4:.1f}" font-size="11.5" text-anchor="end" font-weight="{"700" if i==len(l_rows)-1 else "500"}">{esc(lbl)}</text>')
        x0 = lsx(xmin)
        bw = max(4, lsx(auc) - x0)
        svg.append(f'<rect x="{x0:.1f}" y="{yc-10:.1f}" width="{bw:.1f}" height="20" rx="3" fill="{col}"/>')
        xr = lsx(res)
        svg.append(f'<circle cx="{xr:.1f}" cy="{yc:.1f}" r="5" fill="{ORANGE}" stroke="#FFFFFF" stroke-width="1.3"/>')
        tx = max(x0 + bw, xr) + 8
        svg.append(f'<text x="{tx:.1f}" y="{yc+4:.1f}" font-size="11.5" font-weight="700" fill="{col}">{auc:.3f} ({res:.3f})</text>')

    # Right panel: pDockQ2 median + Key engineering decisions
    svg.append(f'<rect x="746" y="88" width="498" height="440" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    rtitle = "② 왜 이런 차이가 나는가? pDockQ2 중앙값 & MSA 결론" if is_kr else "2. Why Opposite Regimes? Median pDockQ2 & MSA Lessons"
    svg.append(f'<text x="768" y="118" font-size="15" font-weight="700" fill="{NAVY_DARK}">{esc(rtitle)}</text>')
    svg.append(f'<rect x="768" y="132" width="13" height="10" rx="2" fill="{GREEN}"/>')
    svg.append(f'<text x="786" y="141" font-size="11.5" font-weight="600">{"양성 Pos (n=40)" if is_kr else "Positive (n=40)"}</text>')
    svg.append(f'<rect x="910" y="132" width="13" height="10" rx="2" fill="{SLATE}"/>')
    svg.append(f'<text x="928" y="141" font-size="11.5" font-weight="600">{"동일 HLA 음성 Neg (n=60)" if is_kr else "Within-HLA Neg (n=60)"}</text>')

    regimes = [
        ("Boltz-2 (HLA-only)", 0.818, 0.842, "100% / 98.3% docked"),
        ("Boltz-2 (Full MMseqs2)", 0.863, 0.871, "100% / 100% (더 과포화!)"),
        ("AF3 (MMseqs2 no tmpl)", 0.095, 0.059, "100% / 93.3% (신호 보존!)"),
    ] if is_kr else [
        ("Boltz-2 (HLA-only)", 0.818, 0.842, "100% / 98.3% docked"),
        ("Boltz-2 (Full MMseqs2)", 0.863, 0.871, "100% / 100% (even tighter!)"),
        ("AF3 (MMseqs2 no tmpl)", 0.095, 0.059, "100% / 93.3% (calibrated!)"),
    ]
    rx0, rpw, rmt, rph = 915, 210, 158, 195
    for tk in [0.0, 0.4, 0.8, 1.0]:
        x = rx0 + tk * rpw
        svg.append(f'<line x1="{x:.1f}" y1="{rmt}" x2="{x:.1f}" y2="{rmt+rph}" stroke="{GRAY_LIGHT}" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{rmt+rph+17}" font-size="11" text-anchor="middle" fill="{MUTED}">{tk:.1f}</text>')

    for i, (lbl, pv, nv, note) in enumerate(regimes):
        yc = rmt + (i + 0.5) * (rph / 3.0)
        svg.append(f'<text x="{rx0-10}" y="{yc-2:.1f}" font-size="11.5" text-anchor="end" font-weight="600">{esc(lbl)}</text>')
        svg.append(f'<text x="{rx0-10}" y="{yc+13:.1f}" font-size="10" text-anchor="end" fill="{MUTED}">{esc(note)}</text>')
        pw_b = max(4, pv * rpw)
        nw_b = max(4, nv * rpw)
        svg.append(f'<rect x="{rx0:.1f}" y="{yc-14:.1f}" width="{pw_b:.1f}" height="11" rx="2" fill="{GREEN}"/>')
        svg.append(f'<text x="{rx0+pw_b+5:.1f}" y="{yc-5:.1f}" font-size="10.5" font-weight="700" fill="{GREEN}">{pv:.3f}</text>')
        svg.append(f'<rect x="{rx0:.1f}" y="{yc+2:.1f}" width="{nw_b:.1f}" height="11" rx="2" fill="{SLATE}"/>')
        svg.append(f'<text x="{rx0+nw_b+5:.1f}" y="{yc+11:.1f}" font-size="10.5" font-weight="700" fill="{SLATE}">{nv:.3f}</text>')

    # Decision callout box inside right panel
    svg.append(f'<rect x="768" y="388" width="454" height="122" rx="6" fill="#ECFDF5" stroke="{TEAL}" stroke-width="1.2"/>')
    notes = [
        "100쌍 실험이 확정한 실전 규칙 4가지:",
        "1) MMseqs2(196체인 3분 08초) > Jackhmmer(2.5시간, 양성 7.5% 미도킹)",
        "2) Boltz-2에는 Full MSA 금지 (RLRAEAQVK 역전) -> HLA-only 유지",
        "3) AF3+MMseqs2는 GILGFVFTL 0.893 & -염다리(4.5Å) 0.685 발견",
        "4) Boltz2_M32b + AF3_MMseqs2 50:50 결합 -> 0.610 (_residLen 0.613)!",
    ] if is_kr else [
        "Four Concrete Engineering Rules From 100-Pair Audit:",
        "1) Use GPU MMseqs2 (3m08s for 196 chains) & drop Jackhmmer (2.5h)",
        "2) Keep Boltz-2 HLA-only (Full MSA inverted RLRAEAQVK 0.14–0.35)",
        "3) AF3+MMseqs2 excels on GILGFVFTL (0.893) & -salt_bridges (0.685)",
        "4) Boltz2_M32b + AF3_MMseqs2 50:50 stack -> 0.610 (_residLen 0.613)!",
    ]
    for k, ln in enumerate(notes):
        svg.append(f'<text x="780" y="{410+k*21}" font-size="{12 if k==0 else 11}" font-weight="{"700" if k==0 else "500"}" fill="{TEXT}">{esc(ln)}</text>')

    svg.append("</svg>")
    write_and_render(f"fig_engine_4way_{lang}", svg)


def make_fig_3engine(lang):
    """Three-engine zero-shot consensus vs supervised fusion (vdjdb test, n=1,857)."""
    is_kr = lang == "kr"
    W, H = 1280, 580
    svg = svg_header(W, H)
    title = ("3-엔진 공동폴딩 합의: 학습 파라미터 0개의 등가중 순위 평균 (VDJdb 미지 테스트, n = 1,857쌍)" if is_kr
             else "Three-Engine Cofolding Consensus: Zero-Parameter Equal-Weight Rank Mean (VDJdb unseen test, n = 1,857)")
    sub = ("단일 엔진 최고 0.627 → 3-엔진 합의 0.674 · 반대로 같은 데이터로 융합을 지도학습하면 모두 단순 평균 이하로 떨어진다"
           if is_kr else
           "Best single engine 0.627 -> three-engine consensus 0.674, while every supervised fusion trained on the same data lands below the simple mean")
    svg.append(f'<text x="36" y="40" font-size="20" font-weight="700">{esc(title)}</text>')
    svg.append(f'<text x="36" y="65" font-size="13" fill="{MUTED}">{esc(sub)}</text>')

    # ---------------- Left panel: 8-Cluster AUROC ----------------
    svg.append(f'<rect x="36" y="88" width="700" height="462" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    ltitle = ("① 8-클러스터 Macro AUROC (주황 원: 완전 미지 6-Far)" if is_kr
              else "1. 8-Cluster Macro AUROC (Orange Dot: 6-Far, Fully Unseen)")
    svg.append(f'<text x="58" y="118" font-size="15" font-weight="700" fill="{NAVY_DARK}">{esc(ltitle)}</text>')

    l_rows = [
        ("Boltz-2 HLA-only · M32b (131d, 지도학습)" if is_kr else "Boltz-2 HLA-only M32b (131d, supervised)", 0.615, 0.611, NAVY),
        ("AF3 + MMseqs2 (Zero-Shot 4Conf+Hbond)" if is_kr else "AF3 + MMseqs2 (zero-shot 4Conf+Hbond)", 0.622, 0.573, TEAL),
        ("Protenix-v2 + MMseqs2 (Zero-Shot)" if is_kr else "Protenix-v2 + MMseqs2 (zero-shot)", 0.627, 0.581, TEAL),
        ("M33 지도학습 융합 최고 (3,139쌍 학습)" if is_kr else "Best supervised fusion M33 (trained on 3,139)", 0.656, 0.623, PURPLE),
        ("2-Way: Boltz-2 + AF3" if is_kr else "2-Way: Boltz-2 + AF3", 0.658, 0.628, BLUE_MID),
        ("2-Way: Boltz-2 + Protenix-v2" if is_kr else "2-Way: Boltz-2 + Protenix-v2", 0.658, 0.630, BLUE_MID),
        ("3-Way 등가중 순위 평균 ★ (파라미터 0개)" if is_kr else "3-Way equal-weight rank mean (0 params)", 0.674, 0.636, NAVY_DARK),
    ]
    lx0, lpw, lmt, lph = 356, 300, 152, 336
    xmin, xmax = 0.55, 0.70

    def lsx(v):
        return lx0 + (v - xmin) / (xmax - xmin) * lpw

    for tk in (0.55, 0.60, 0.65, 0.70):
        x = lsx(tk)
        svg.append(f'<line x1="{x:.1f}" y1="{lmt}" x2="{x:.1f}" y2="{lmt+lph}" stroke="{GRAY_LIGHT}" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{lmt+lph+20}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{tk:.2f}</text>')
    svg.append(f'<text x="{lx0+lpw*0.5:.1f}" y="{lmt+lph+42}" font-size="12" text-anchor="middle" font-weight="600">{esc("8-클러스터 Macro AUROC (동일 1,857쌍)" if is_kr else "8-Cluster Macro AUROC (same 1,857 pairs)")}</text>')

    for i, (lbl, auc, far, col) in enumerate(l_rows):
        yc = lmt + (i + 0.5) * (lph / len(l_rows))
        if i == len(l_rows) - 1:
            svg.append(f'<rect x="50" y="{yc-20:.1f}" width="672" height="40" rx="5" fill="#EFF6FF" stroke="{NAVY}" stroke-width="1"/>')
        svg.append(f'<text x="{lx0-10}" y="{yc+4:.1f}" font-size="11.5" text-anchor="end" font-weight="{"700" if i==len(l_rows)-1 else "500"}">{esc(lbl)}</text>')
        x0 = lsx(xmin)
        bw = max(4, lsx(auc) - x0)
        svg.append(f'<rect x="{x0:.1f}" y="{yc-10:.1f}" width="{bw:.1f}" height="20" rx="3" fill="{col}"/>')
        xf = lsx(far)
        svg.append(f'<circle cx="{xf:.1f}" cy="{yc:.1f}" r="5" fill="{ORANGE}" stroke="#FFFFFF" stroke-width="1.3"/>')
        tx = max(x0 + bw, xf) + 8
        svg.append(f'<text x="{tx:.1f}" y="{yc+4:.1f}" font-size="11.5" font-weight="700" fill="{col}">{auc:.3f} ({far:.3f})</text>')

    # ---------------- Right panel: CV -> test inversion ----------------
    svg.append(f'<rect x="756" y="88" width="488" height="462" rx="8" fill="#F8FAFC" stroke="{BORDER}"/>')
    rtitle = ("② 학습 CV는 일반화를 순위화하지 못한다" if is_kr
              else "2. Training CV Does Not Rank Generalization")
    svg.append(f'<text x="778" y="118" font-size="15" font-weight="700" fill="{NAVY_DARK}">{esc(rtitle)}</text>')
    svg.append(f'<rect x="778" y="132" width="13" height="10" rx="2" fill="{SLATE}"/>')
    svg.append(f'<text x="796" y="141" font-size="11.5" font-weight="600">{esc("학습 5-Fold CV" if is_kr else "Training 5-fold CV")}</text>')
    svg.append(f'<rect x="920" y="132" width="13" height="10" rx="2" fill="{RED}"/>')
    svg.append(f'<text x="938" y="141" font-size="11.5" font-weight="600">{esc("미지 펩타이드 테스트" if is_kr else "Unseen-peptide test")}</text>')

    inv = [
        ("ESM-2 TCR16 추가" if is_kr else "Adding ESM-2 TCR16", 0.716, 0.595, "shortcut_gap < 0"),
        ("Early fusion 151d" if is_kr else "Early fusion 151d", 0.649, 0.594, "6-Far 0.611 -> 0.594"),
        ("Early fusion 167d TabPFN" if is_kr else "Early fusion 167d TabPFN", 0.676, 0.632, "6-Far 0.577 (최악)" if is_kr else "6-Far 0.577 (worst)"),
    ]
    rx0, rpw, rmt, rph = 948, 180, 162, 186
    for tk in (0.55, 0.65, 0.75):
        x = rx0 + (tk - 0.55) / 0.20 * rpw
        svg.append(f'<line x1="{x:.1f}" y1="{rmt}" x2="{x:.1f}" y2="{rmt+rph}" stroke="{GRAY_LIGHT}" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{rmt+rph+17}" font-size="11" text-anchor="middle" fill="{MUTED}">{tk:.2f}</text>')

    def rsx(v):
        return (v - 0.55) / 0.20 * rpw

    for i, (lbl, cv, te, note) in enumerate(inv):
        yc = rmt + (i + 0.5) * (rph / 3.0)
        svg.append(f'<text x="{rx0-10}" y="{yc-2:.1f}" font-size="11.5" text-anchor="end" font-weight="600">{esc(lbl)}</text>')
        svg.append(f'<text x="{rx0-10}" y="{yc+13:.1f}" font-size="10" text-anchor="end" fill="{MUTED}">{esc(note)}</text>')
        svg.append(f'<rect x="{rx0:.1f}" y="{yc-14:.1f}" width="{max(4, rsx(cv)):.1f}" height="11" rx="2" fill="{SLATE}"/>')
        svg.append(f'<text x="{rx0+max(4, rsx(cv))+5:.1f}" y="{yc-5:.1f}" font-size="10.5" font-weight="700" fill="{SLATE}">{cv:.3f}</text>')
        svg.append(f'<rect x="{rx0:.1f}" y="{yc+2:.1f}" width="{max(4, rsx(te)):.1f}" height="11" rx="2" fill="{RED}"/>')
        svg.append(f'<text x="{rx0+max(4, rsx(te))+5:.1f}" y="{yc+11:.1f}" font-size="10.5" font-weight="700" fill="{RED}">{te:.3f}</text>')

    svg.append(f'<rect x="778" y="392" width="444" height="140" rx="6" fill="#ECFDF5" stroke="{TEAL}" stroke-width="1.2"/>')
    notes = [
        "36시간 스프린트가 확정한 실전 규칙 5가지:",
        "1) 엔진 추가(18h, +0.059) >> 피처 추가(3주, +0.005)",
        "2) 융합은 등가중 순위 평균 — 지도학습 융합 전부 기각",
        "3) 엔진마다 MSA 레시피가 다르다 (Boltz-2는 HLA-only 고정)",
        "4) 채택 1차 기준은 정확도가 아니라 양성/음성 분리",
        "5) 모델 선택은 CV가 아니라 클러스터 분리 홀드아웃으로",
    ] if is_kr else [
        "Five Rules Fixed By The 36-Hour Sprint:",
        "1) Adding engines (18h, +0.059) >> adding features (3wk, +0.005)",
        "2) Fuse by equal-weight rank mean; all supervised fusion rejected",
        "3) MSA recipe is engine-specific (keep Boltz-2 HLA-only)",
        "4) Screen on positive/negative separation, not accuracy",
        "5) Select models on a cluster-disjoint holdout, never on CV",
    ]
    for k, ln in enumerate(notes):
        svg.append(f'<text x="790" y="{414+k*21}" font-size="{12 if k==0 else 11}" font-weight="{"700" if k==0 else "500"}" fill="{TEXT}">{esc(ln)}</text>')

    svg.append("</svg>")
    write_and_render(f"fig_3engine_{lang}", svg)


def make_fig_dataset_map(lang):
    """Log-log map of the datasets: how broad in TCRs vs peptides, and what we folded."""
    import math
    is_kr = lang == "kr"
    W, H = 1150, 790
    svg = svg_header(W, H)
    ARROW = "→"
    title = ("데이터셋 지도 — 무엇이 넓고, 무엇을 이미 접었는가" if is_kr
             else "Dataset Map — What Is Broad Where, and What We Have Folded")
    sub = ("가로는 TCR 다양성, 세로는 펩타이드 다양성(둘 다 로그 눈금). 원 크기는 복합체 수."
           if is_kr else
           "Horizontal: TCR diversity. Vertical: peptide diversity. Both log. Circle size tracks complex count.")
    svg.append('<text x="28" y="42" font-size="27" font-weight="700">%s</text>' % esc(title))
    svg.append('<text x="28" y="71" font-size="17" fill="%s">%s</text>' % (MUTED, esc(sub)))

    X0, X1, Y0, Y1 = 150, 1075, 130, 605
    LX, LY = 6.0, 4.0
    fx = lambda v: X0 + math.log10(max(v, 1)) / LX * (X1 - X0)
    fy = lambda v: Y1 - math.log10(max(v, 1)) / LY * (Y1 - Y0)

    svg.append('<rect x="%d" y="%d" width="%.0f" height="%.0f" fill="#FFF7ED" opacity="0.7"/>'
               % (X0, Y0, (X1 - X0) / 2, (Y1 - Y0) / 2))
    svg.append('<rect x="%.0f" y="%.0f" width="%.0f" height="%.0f" fill="#ECFDF5" opacity="0.7"/>'
               % (X0 + (X1 - X0) / 2, Y0 + (Y1 - Y0) / 2, (X1 - X0) / 2, (Y1 - Y0) / 2))
    svg.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="%s" stroke-width="1.4"/>'
               % (X0, Y0, X1 - X0, Y1 - Y0, BORDER))

    xt = ["1", "10", "100", "1K", "10K", "100K", "1M"]
    yt = ["1", "10", "100", "1K", "10K"]
    for d in range(int(LX) + 1):
        x = X0 + d / LX * (X1 - X0)
        svg.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>' % (x, Y0, x, Y1, GRAY_LIGHT))
        svg.append('<text x="%.1f" y="%d" font-size="15" text-anchor="middle" fill="%s">%s</text>' % (x, Y1 + 26, MUTED, xt[d]))
    for d in range(int(LY) + 1):
        y = Y1 - d / LY * (Y1 - Y0)
        svg.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1"/>' % (X0, y, X1, y, GRAY_LIGHT))
        svg.append('<text x="%d" y="%.1f" font-size="15" text-anchor="end" fill="%s">%s</text>' % (X0 - 12, y + 5, MUTED, yt[d]))

    svg.append('<text x="%.0f" y="%d" font-size="19" text-anchor="middle" font-weight="700">%s</text>'
               % ((X0 + X1) / 2, Y1 + 56, esc("고유 TCR 수" if is_kr else "unique TCRs")))
    ymid = (Y0 + Y1) / 2
    svg.append('<text x="46" y="%.0f" font-size="19" text-anchor="middle" font-weight="700" transform="rotate(-90 46 %.0f)">%s</text>'
               % (ymid, ymid, esc("고유 펩타이드 수" if is_kr else "unique peptides")))

    q1 = ("TCR 좁고 펩타이드 넓음 " + ARROW + " 활성화 강도를 잰다") if is_kr else ("few TCRs, many peptides " + ARROW + " activation strength")
    q2 = ("TCR 넓고 펩타이드 좁음 " + ARROW + " 새 TCR 일반화를 잰다") if is_kr else ("many TCRs, few peptides " + ARROW + " generalization to new TCRs")
    svg.append('<text x="%d" y="%d" font-size="16" font-weight="700" fill="%s">%s</text>' % (X0 + 16, Y0 + 26, ORANGE, esc(q1)))
    svg.append('<text x="%d" y="%d" font-size="16" font-weight="700" text-anchor="end" fill="%s">%s</text>' % (X1 - 16, Y1 - 14, TEAL, esc(q2)))

    pts = [
        ("VDJdb 전체 (Human MHC-I)" if is_kr else "VDJdb, all human MHC-I",
         "접을 수 있는 복합체 156,916" if is_kr else "156,916 foldable complexes",
         142793, 2810, 156916, BLUE_MID, False, "sr"),
        ("우리 VDJdb 5K" if is_kr else "our VDJdb 5K",
         "4,997 · 3엔진 × 5시드 완료" if is_kr else "4,997 · 3 engines × 5 seeds",
         4730, 137, 4997, BLUE_MID, True, "ne"),
        ("IMMREP25", "10,000 중 7,900 접음" if is_kr else "7,900 of 10,000 folded",
         992, 20, 10000, TEAL, True, "ne"),
        ("VDJdb CD137" if is_kr else "VDJdb CD137 subset",
         "462 · BATCAVE에 전부 포함" if is_kr else "462 · fully inside BATCAVE",
         7, 290, 462, ORANGE, False, "se"),
        ("BATCAVE MHC-I (사람)" if is_kr else "BATCAVE MHC-I, human",
         "11,207 · TCR 59 · 어세이 12종" if is_kr else "11,207 · 59 TCRs · 12 assays",
         59, 3122, 11207, RED, False, "ne"),
    ]
    for name, sub2, tcr, pep, n, col, folded, side in pts:
        cx, cy = fx(tcr), fy(pep)
        r = 7 + math.sqrt(n) / 11
        dash = '' if folded else ' stroke-dasharray="6 4"'
        svg.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" fill-opacity="%.2f" stroke="%s" stroke-width="2.6"%s/>'
                   % (cx, cy, r, col, 0.85 if folded else 0.16, col, dash))
        dx, dy, anc = 18, -4, "start"
        if side == "sw": dx, dy, anc = -18, 2, "end"
        if side == "s":  dx, dy, anc = -r, r + 34, "end"
        if side == "se": dx, dy, anc = 18, 28, "start"
        tx = cx + dx + (r if dx > 0 else -r)
        ty = cy + dy
        if side == "sr":  # under the circle, right edges aligned
            tx, ty, anc = cx + r, cy + r + 34, "end"
        svg.append('<text x="%.1f" y="%.1f" font-size="19" font-weight="700" text-anchor="%s" fill="%s">%s</text>'
                   % (tx, ty, anc, TEXT, esc(name)))
        svg.append('<text x="%.1f" y="%.1f" font-size="16" text-anchor="%s" fill="%s">%s</text>'
                   % (tx, ty + 22, anc, MUTED, esc(sub2)))

    # CD137 is contained in BATCAVE
    ax1, ay1 = fx(7), fy(290)
    ax2, ay2 = fx(59), fy(3122)
    svg.append('<path d="M %.1f %.1f Q %.1f %.1f %.1f %.1f" fill="none" stroke="%s" stroke-width="2.2" stroke-dasharray="7 5"/>'
               % (ax1 + 14, ay1 - 10, (ax1 + ax2) / 2 - 40, (ay1 + ay2) / 2 - 30, ax2 - 20, ay2 + 12, RED))
    svg.append('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s"/>'
               % (ax2 - 14, ay2 + 8, ax2 - 26, ay2 + 20, ax2 - 24, ay2 + 6, RED))
    msg = "CD137 462건의 TCR 7개가\nBATCAVE에 전부 들어 있음" if is_kr else "all 7 CD137 TCRs are\nalready inside BATCAVE"
    for k, ln in enumerate(msg.split("\n")):
        svg.append('<text x="%.1f" y="%.1f" font-size="15" font-weight="700" fill="%s">%s</text>'
                   % (ax1 + 25, ay1 + 87 + k * 19, RED, esc(ln)))

    ly = Y1 + 92
    svg.append('<text x="28" y="%d" font-size="17" font-weight="700">%s</text>'
               % (ly, esc("색 = 라벨이 재는 것" if is_kr else "Colour = what the label measures")))
    lx = 215 if is_kr else 345
    leg = ([("결합", BLUE_MID), ("특이성 (활성화를 검출기로)", TEAL), ("활성화 강도", RED)] if is_kr
           else [("binding", BLUE_MID), ("specificity (activation as detector)", TEAL), ("activation strength", RED)])
    for txt, c in leg:
        svg.append('<circle cx="%d" cy="%d" r="8" fill="%s"/>' % (lx, ly - 6, c))
        svg.append('<text x="%d" y="%d" font-size="17" fill="%s">%s</text>' % (lx + 16, ly, MUTED, esc(txt)))
        lx += 30 + int(len(txt) * (15.4 if is_kr else 8.6))
    ly2 = ly + 32
    svg.append('<text x="28" y="%d" font-size="17" font-weight="700">%s</text>'
               % (ly2, esc("채움 = 접은 상태" if is_kr else "Fill = folding status")))
    fx0 = 215 if is_kr else 285
    svg.append('<circle cx="%d" cy="%d" r="8" fill="%s" fill-opacity="0.85" stroke="%s" stroke-width="2"/>' % (fx0, ly2 - 6, SLATE, SLATE))
    svg.append('<text x="%d" y="%d" font-size="17" fill="%s">%s</text>' % (fx0 + 16, ly2, MUTED, esc("접음" if is_kr else "folded")))
    off = fx0 + (112 if is_kr else 150)
    svg.append('<circle cx="%d" cy="%d" r="8" fill="%s" fill-opacity="0.16" stroke="%s" stroke-width="2" stroke-dasharray="4 3"/>' % (off, ly2 - 6, SLATE, SLATE))
    svg.append('<text x="%d" y="%d" font-size="17" fill="%s">%s</text>' % (off + 16, ly2, MUTED, esc("아직 안 접음" if is_kr else "not folded yet")))
    svg.append("</svg>")
    write_and_render("fig_dataset_map_%s" % lang, svg)


def make_fig_coverage_funnel(lang):
    """How thin a slice of VDJdb we have actually folded, and where activation sits."""
    import math
    is_kr = lang == "kr"
    W, H = 1150, 770
    svg = svg_header(W, H)
    title = ("우리가 실제로 구조로 본 것 — 28만 건에서 21건까지" if is_kr
             else "What We Have Actually Folded — from 286K down to 21")
    sub = ("VDJdb Human MHC-I 기준. 막대 폭은 로그 눈금입니다(선형이면 마지막 칸이 보이지 않습니다)."
           if is_kr else
           "VDJdb human MHC-I. Bar width is on a log scale — on a linear one the last step would be invisible.")
    svg.append('<text x="28" y="42" font-size="27" font-weight="700">%s</text>' % esc(title))
    svg.append('<text x="28" y="71" font-size="17" fill="%s">%s</text>' % (MUTED, esc(sub)))

    stages = [
        (285938, "VDJdb Human MHC-I 레코드" if is_kr else "VDJdb human MHC-I records", "#DBEAFE", NAVY, False),
        (184957, "α·β 둘 다 있는 것 (접기 최소 조건)" if is_kr else "has both α and β (minimum to fold)", "#BFDBFE", NAVY, False),
        (156916, "중복 제거한 고유 복합체" if is_kr else "unique complexes after dedup", "#93C5FD", NAVY, False),
        (4997,   "우리가 실제로 접은 것" if is_kr else "what we actually folded", BLUE_MID, "#FFFFFF", True),
        (21,     "그중 활성화 어세이 유래" if is_kr else "from an activation assay", RED, "#FFFFFF", True),
    ]
    WMAX, WMIN = 880, 270
    lo, hi = math.log10(21), math.log10(285938)
    wof = lambda n: WMIN + (WMAX - WMIN) * (math.log10(n) - lo) / (hi - lo)
    CX, Y0, BH, GAP = 575, 120, 64, 30

    for i, (n, name, fill, txt, solid) in enumerate(stages):
        w = wof(n)
        y = Y0 + i * (BH + GAP)
        x = CX - w / 2
        svg.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" rx="7" fill="%s" stroke="%s" stroke-width="1.6"/>'
                   % (x, y, w, BH, fill, NAVY if not solid else fill))
        svg.append('<text x="%.1f" y="%d" font-size="25" font-weight="700" fill="%s">%s</text>'
                   % (x + 18, y + 29, txt if solid else TEXT, "{:,}".format(n)))
        svg.append('<text x="%.1f" y="%d" font-size="17" fill="%s">%s</text>'
                   % (x + 18, y + 52, txt if solid else MUTED, esc(name)))
        if i < len(stages) - 1:
            nxt = stages[i + 1][0]
            pct = nxt / n * 100
            ay = y + BH + GAP / 2
            svg.append('<text x="%d" y="%.1f" font-size="18" font-weight="700" text-anchor="end" fill="%s">%s</text>'
                       % (W - 30, ay + 6, AMBER_T if pct >= 10 else RED,
                          esc(("남는 비율 " if is_kr else "kept ") + ("%.1f%%" % pct if pct >= 1 else "%.2f%%" % pct))))
            svg.append('<line x1="%d" y1="%d" x2="%d" y2="%.1f" stroke="%s" stroke-width="2"/>'
                       % (CX, y + BH + 2, CX, ay + 5, SLATE))
            svg.append('<polygon points="%d,%.1f %d,%.1f %d,%.1f" fill="%s"/>'
                       % (CX, ay + 11, CX - 6, ay + 2, CX + 6, ay + 2, SLATE))

    yb = Y0 + len(stages) * (BH + GAP) + 16
    svg.append('<rect x="28" y="%d" width="%d" height="56" rx="8" fill="#FEF2F2" stroke="%s" stroke-width="1.5"/>'
               % (yb, W - 56, RED))
    l1 = ("결합 쪽으로는 3.2%를 봤고, 활성화 쪽으로는 0.007%를 봤습니다 — 28만 건 중 21건, 약 13,600분의 1입니다."
          if is_kr else
          "On the binding side we have seen 3.2%; on the activation side 0.007% — 21 of 286K, about one in 13,600.")
    svg.append('<text x="%d" y="%d" font-size="19" font-weight="700" text-anchor="middle" fill="%s">%s</text>'
               % (W // 2, yb + 34, RED, esc(l1)))

    yc = yb + 70
    svg.append('<rect x="28" y="%d" width="%d" height="62" rx="8" fill="%s" stroke="%s" stroke-width="1.4"/>'
               % (yc, W - 56, BG_SOFT, BORDER))
    l2 = ("활성화는 VDJdb에 거의 없습니다. 기능 어세이 레코드가 전체 28만 건 중 약 900건뿐입니다."
          if is_kr else
          "VDJdb barely contains activation: only about 900 functional-assay records out of 286K.")
    l3 = ("따로 받아 둔 BATCAVE MHC-I(사람) 11,207건 · TCR 59 · 펩타이드 3,122종이 이 자리를 메웁니다 — 아직 접지 않았습니다."
          if is_kr else
          "BATCAVE MHC-I (human), already downloaded — 11,207 rows, 59 TCRs, 3,122 peptides — fills that gap. Not folded yet.")
    svg.append('<text x="46" y="%d" font-size="17" font-weight="700" fill="%s">%s</text>' % (yc + 25, TEXT, esc(l2)))
    svg.append('<text x="46" y="%d" font-size="17" fill="%s">%s</text>' % (yc + 48, MUTED, esc(l3)))
    svg.append("</svg>")
    write_and_render("fig_coverage_funnel_%s" % lang, svg)


if __name__ == "__main__":
    make_fig_mech_en()
    for lang in ("kr", "en"):
        make_fig_progression(lang)
        make_fig_immrep_tapas(lang)
        make_fig_boltz_overconf(lang)
        make_fig_engine_4way(lang)
        make_fig_3engine(lang)
        make_fig_smd_compare(lang)
        make_fig_strategy_pipeline(lang)
        make_fig_strategy_map(lang)
        make_fig_dataset_map(lang)
        make_fig_coverage_funnel(lang)
    print("All report figures generated cleanly.")
