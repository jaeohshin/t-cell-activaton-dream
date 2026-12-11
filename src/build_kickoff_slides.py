"""
Generate a 16-slide minimalist white-background kickoff presentation (.pptx, 16:9,
directly importable into Google Slides) for teammates starting on the
CASP-DREAM TAP Challenge.

Run with:
  /home/jaeohshin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
      /data/work/dream/src/build_kickoff_slides.py
"""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = "/data/work/dream"
OUT_PPTX = f"{ROOT}/results/CASP_DREAM_TAP_Kickoff_Slides.pptx"
PYMOL = f"{ROOT}/results/pymol"
FIGS = f"{ROOT}/results/figs/slides"

# Pure white + black ink + 2 accent colors (Deep Blue & Amber)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

NAVY = RGBColor(0x1D, 0x4E, 0xD8)        # Accent 1: structure, winners, key physics
NAVY_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
AMBER = RGBColor(0xD9, 0x77, 0x06)       # Accent 2: warnings, traps, shear force
AMBER_SOFT = RGBColor(0xFF, 0xF7, 0xED)

FONT_MAIN = "DejaVu Sans"


def new_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_blank_slide(prs, section, title, page_num, total=16, citation=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE

    # Section tag
    tb_sec = slide.shapes.add_textbox(Inches(0.5), Inches(0.22), Inches(11.0), Inches(0.24))
    tf = tb_sec.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = section.upper()
    p.font.name = FONT_MAIN
    p.font.size = Pt(9.0)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Slide title
    tb_tit = slide.shapes.add_textbox(Inches(0.5), Inches(0.45), Inches(12.33), Inches(0.52))
    tf = tb_tit.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(18.5)
    p.font.bold = True
    p.font.color.rgb = BLACK

    # Top divider
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.02), Inches(12.33), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer citation + slide number
    f_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(7.02), Inches(12.33), Inches(0.01))
    f_line.fill.solid()
    f_line.fill.fore_color.rgb = BORDER
    f_line.line.fill.background()

    if citation:
        tb_cit = slide.shapes.add_textbox(Inches(0.5), Inches(7.06), Inches(11.4), Inches(0.36))
        tfc = tb_cit.text_frame
        tfc.word_wrap = True
        tfc.margin_left = tfc.margin_right = tfc.margin_top = tfc.margin_bottom = 0
        pc = tfc.paragraphs[0]
        pc.text = citation
        pc.font.name = FONT_MAIN
        pc.font.size = Pt(7.8)
        pc.font.color.rgb = MUTED

    tb_pg = slide.shapes.add_textbox(Inches(12.0), Inches(7.06), Inches(0.83), Inches(0.32))
    tfp = tb_pg.text_frame
    tfp.margin_left = tfp.margin_right = tfp.margin_top = tfp.margin_bottom = 0
    pp = tfp.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / {total}"
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(8.5)
    pp.font.color.rgb = MUTED

    return slide


def add_card(slide, left, top, width, height, title=None, accent=None, bg_color=LIGHT_BG, border_color=BORDER):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.02
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = border_color
    box.line.width = Pt(0.9)

    if accent is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.055))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()

    y_text = top + (0.12 if accent is None else 0.14)
    if title:
        tb_t = slide.shapes.add_textbox(Inches(left + 0.16), Inches(y_text), Inches(width - 0.32), Inches(0.48))
        tf = tb_t.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_MAIN
        p.font.size = Pt(11.6)
        p.font.bold = True
        p.font.color.rgb = accent if accent is not None else BLACK
        # Give extra breathing room if title is long enough to wrap onto 2 lines
        is_two_line = len(title) > max(26, int((width - 0.32) * 8.2))
        y_text += (0.50 if is_two_line else 0.36)
    return y_text


def add_sentences(slide, left, top, width, height, items, font_size=10.2, space_after=6.0):
    """items: list of (bold_prefix_or_None, sentence_text, prefix_color_or_None)"""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.16
        if isinstance(item, str):
            r = p.add_run()
            r.text = item
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK
        else:
            pref, body, pcol = item
            if pref:
                r1 = p.add_run()
                r1.text = pref + " "
                r1.font.name = FONT_MAIN
                r1.font.size = Pt(font_size)
                r1.font.bold = True
                r1.font.color.rgb = pcol if pcol is not None else BLACK
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = BLACK
    return tb


def add_picture_fit(slide, path, left, top, max_w, max_h):
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        w = max_w
        h = w / ratio
    else:
        h = max_h
        w = h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return x, y, w, h


def add_table(slide, left, top, width, row_h, headers, rows, col_widths, highlight_rows=None, font_size=9.4):
    highlight_rows = highlight_rows or {}
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_h * n_rows))
    tbl = shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Header
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = BLACK

    for ri, row in enumerate(rows, start=1):
        hl = highlight_rows.get(ri - 1)
        bg = NAVY_SOFT if hl == "navy" else (AMBER_SOFT if hl == "amber" else (WHITE if ri % 2 == 1 else LIGHT_BG))
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.bold = (hl is not None and (ci == 0 or "**" in str(val)))
            if "**" in p.text:
                p.text = p.text.replace("**", "")
                p.font.bold = True
            p.font.color.rgb = NAVY if (hl == "navy" and ci in (0, 2, 3)) else BLACK
    return shape


def build():
    prs = new_deck()

    # =========================================================================
    # SLIDE 1: Title & Team Kickoff Overview
    # =========================================================================
    s = add_blank_slide(
        prs,
        "CASP-DREAM TAP Challenge · Team Kickoff Brief",
        "Predicting T-Cell Activation for Unseen Peptides: Prior Findings & Launchpad",
        1,
        citation="Benchmark: VDJdb (2026-11-06) with strict >=5-edit peptide split. 28 prior baseline runs + 5,000 Boltz-2 4-chain complexes (25,000 structures).",
    )
    add_card(s, 0.5, 1.25, 12.33, 1.35, accent=NAVY, bg_color=NAVY_SOFT, border_color=NAVY)
    add_sentences(s, 0.72, 1.44, 11.9, 1.05, [
        ("Mission of This Deck:", "This briefing equips teammates who are new to TCR–pMHC modeling with our validated findings, dead-end warnings, and a complete 5,000-complex structural codebase to build stronger models from day one.", NAVY),
        ("Core Conclusion:", "Sequence-only models fail at ~0.50 on unseen peptides; predicting 4-chain Boltz-2 5-seed ensembles, removing TCR/HLA scaffold features, extracting 3D interface chemistry/RMSD/NMA/shear physics, and training with within-HLA ranking boosts 8-Cluster AUROC to 0.610–0.611 and doubly-unseen 6-Far AUROC to 0.605.", BLACK),
    ], font_size=10.6, space_after=8)

    # 3 Bottom Cards
    c_w = 3.92
    add_card(s, 0.5, 2.85, c_w, 3.85, title="1. What the Challenge Asks", accent=NAVY)
    add_sentences(s, 0.68, 3.45, c_w - 0.36, 3.05, [
        ("Four Input Sequences:", "Models receive CDR3alpha, CDR3beta, peptide, and HLA pseudosequence and must output a calibrated activation probability.", BLACK),
        ("Strict Unseen Evaluation:", "Test peptides must be at least 4 Levenshtein edits from every training peptide; our benchmark enforces >=5 edits across all 14 test peptides.", BLACK),
        ("Key Metric (AUC_0.1):", "Early top-10% enrichment per peptide drives wet-lab screening efficiency, alongside hard same-HLA discrimination.", BLACK),
    ], font_size=10.2, space_after=8)

    add_card(s, 4.7, 2.85, c_w, 3.85, title="2. What We Already Tested", accent=AMBER)
    add_sentences(s, 4.88, 3.45, c_w - 0.36, 3.05, [
        ("28 Sequence & pMHC Runs:", "Trees, ESM-2, CNNs, contrastive learning, retrieval, NetTCR-2.2, ERGO-II, and pMHC-only structures all failed to generalize above random.", BLACK),
        ("5,000 4-Chain Ensembles (M21–M30):", "We extracted 3D RMSD/PDE, ΔSASA chemistry, continuous vdW/solvation, NMA stiffness, GPU shear rupture physics, and diagnosed GNN & pMHC-delta limits.", BLACK),
        ("Rigorous Audits:", "We uncovered hidden length, NLV cluster, and crystal-database confounders so teammates never mistake dataset artifacts for real physics.", AMBER),
    ], font_size=10.0, space_after=8)

    add_card(s, 8.9, 2.85, c_w, 3.85, title="3. Ready-to-Use Assets", accent=NAVY)
    add_sentences(s, 9.08, 3.45, c_w - 0.36, 3.05, [
        ("Precomputed 5K Feature Tables:", "4,996 valid complexes with Boltz-2 interface/ΔSASA/RMSD (111d), continuous energy (64d), NMA dynamics, and GPU shear catch-bond features (60d) sit ready in CSV.", BLACK),
        ("Clean Evaluation Harness:", "Macro AUROC, tie-safe macro AUC_0.1, within-HLA vs across-HLA split, 8-cluster, and 6 doubly-unseen test checks run reproducibly.", BLACK),
        ("Clear Next Frontiers:", "Stronger co-folding (AF3/Chai-1), unbound TCR folding, and cross-allele diverse 5K data sit ready to push past 0.61.", BLACK),
    ], font_size=10.0, space_after=8)

    # =========================================================================
    # SLIDE 2: Key Takeaway #1 (Upfront)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 1 · Core Findings Upfront (1 / 2)",
        "Sequence Models Memorize Epitopes; 3D Interface Ensembles Break the Wall",
        2,
        citation="Comparison on exact same n=1,857 test complexes (14 unseen peptides, >=5 edits from train; 8 independent clusters; 6 non-A*02 peptides >=5 edits from STCRDab & train).",
    )
    add_sentences(s, 0.5, 1.15, 12.33, 0.55, [
        ("Upfront Result:", "Under strict unseen evaluation and hard same-HLA decoys, sequence SOTA stays near random (0.47–0.52), while our 4-chain 3D interface physics + within-HLA ranking pipeline reaches 0.610–0.611 across independent clusters and 0.605 on doubly-unseen non-A*02 peptides.", NAVY),
    ], font_size=10.3, space_after=4)

    headers = ["Method / Model Family", "14-Peptide\nAUROC (AUC0.1)", "8-Cluster\nAUROC (AUC0.1)", "6-Far Non-A*02\nAUROC (AUC0.1)", "Hard within-HLA\nAUROC"]
    rows = [
        ["Random Baseline (coin flip)", "0.500 (0.050)", "0.500 (0.050)", "0.500 (0.050)", "0.500"],
        ["NetTCR-2.2 / ERGO-II (official retrained)", "0.504–0.529", "0.471–0.495", "0.464–0.467", "0.471–0.506"],
        ["ESM-2 Fine-tuned (35M cross-encoder)", "0.497 (0.040)", "0.523 (0.053)", "0.517 (0.050)", "0.486"],
        ["STCRDab Contact Potential (220 crystals, 0 params)", "0.545 (0.069)", "0.537 (0.064)", "0.499 (0.040)", "0.506"],
        ["Full Boltz-2 Ensemble (212 feats, w/ scaffold)", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533"],
        ["Gen-1 Scaffold-Removed Interface (M21, 109d)", "0.565 (0.127)", "0.570 (0.115)", "0.545 (0.087)", "0.560"],
        ["**3D Interface + ΔSASA/RMSD + Phys/Shear (M29b 114d)**", "**0.611 (0.115)**", "**0.611 (0.129)**", "0.597 (0.114)", "**0.590**"],
        ["**Within-HLA Diff + Ranking Interface (M30 103d)**", "**0.610 (0.141)**", "**0.610 (0.132)**", "**0.605 (0.117)**", "**0.590**"],
    ]
    add_table(s, 0.5, 1.75, 12.33, 0.42, headers, rows, [4.73, 1.9, 1.9, 1.9, 1.9], highlight_rows={6: "navy", 7: "navy"}, font_size=9.4)

    add_card(s, 0.5, 5.75, 5.95, 1.10, title="Why Early Enrichment (AUC_0.1) Matters Most", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 0.68, 6.18, 5.6, 0.6, [
        "Experimentalists only test top-ranked candidates. Raising macro AUC_0.1 from 0.048–0.055 (sequence SOTA) to 0.132–0.141 nearly triples true activators inside the top 10%.",
    ], font_size=9.8)

    add_card(s, 6.68, 5.75, 6.15, 1.10, title="Why 8-Cluster and 6-Far Metrics Are Included", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 6.86, 6.18, 5.8, 0.6, [
        "Half of our 14 test peptides are single-aa variants of NLVPMVATV. Evaluating across 8 independent clusters and 6 non-A*02 peptides proves gains are not NLV memorization.",
    ], font_size=9.8)

    # =========================================================================
    # SLIDE 3: Key Takeaway #2 (Upfront)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 1 · Core Findings Upfront (2 / 2)",
        "Three Design Rules Discovered Across 5,000 Folded Complexes",
        3,
        citation="Scaffold-removal and confounder regressions logged in results/M21_final_summary.csv and results/M21_audit_checks.json.",
    )
    add_sentences(s, 0.5, 1.15, 12.33, 0.48, [
        ("Before diving into details:", "Three architectural rules separate genuine unseen-epitope generalization from overfitting traps when modeling TCR–pMHC complexes.", BLACK),
    ], font_size=10.5, space_after=4)

    cards = [
        ("Rule 1 · Fold All 4 Chains & Distill 3D Interface Physics", NAVY, [
            ("Do Not Fold pMHC Alone:", "Using 94 Boltz-2 features from pMHC without TCR drops within-HLA AUROC to 0.326–0.371 because continuous geometry hashes peptide IDs.", BLACK),
            ("Explicit 3D Invariants Beat GNNs Here:", "Kabsch-aligned 5-seed 3D RMSD, PDE uncertainty, buried ΔSASA chemistry, continuous vdW/solvation, NMA stiffness, and GPU shear pulling reach 0.610–0.611, whereas 5-seed GNNs failed (0.463–0.464).", BLACK),
        ]),
        ("Rule 2 · Remove Scaffold & across-HLA Shortcuts", NAVY, [
            ("Drop TCR/HLA & Global Confidence:", "Training solely on 156 scaffold features gets 0.700 CV yet collapses to 0.502 Test; dropping scaffold & global confidence eliminates CV->Test overfitting (0.594 CV -> 0.610 Test).", BLACK),
            ("Train Strictly on within-HLA Differences:", "Removing across-HLA negatives from training (M30 withinOnly_rank) raises 6-Far to 0.605, within-HLA to 0.590, and halves shortcut_gap (+0.041 -> +0.023).", BLACK),
        ]),
        ("Rule 3 · Audit Length & Epitope Cluster Confounders", AMBER, [
            ("Watch Out for -len(CDR3alpha):", "Because 7 test peptides belong to the NLV cluster (shorter CDR3alpha), minus CDR3alpha length alone scores 0.622 on raw 14p average yet collapses to 0.500 on 6-Far.", BLACK),
            ("Clean Signal Survives Strict Controls:", "Our M29b (114d) and M30 (103d / 30d) scores retain 0.599–0.607 on 8-Cluster and 0.596–0.601 on 6-Far after removing CDR3 lengths, with controlled beta = +0.366 to +0.484.", BLACK),
        ]),
    ]
    for i, (ctitle, acc, bullets) in enumerate(cards):
        x = 0.5 + i * 4.21
        yt = add_card(s, x, 1.72, 3.91, 5.08, title=ctitle, accent=acc)
        add_sentences(s, x + 0.16, yt, 3.59, 6.65 - yt, bullets, font_size=9.9, space_after=8)

    # =========================================================================
    # SLIDE 4: Biological Background I — Anatomy
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 2 · Biological Background (1 / 3)",
        "What Are the Four Sequences? Anatomy of the TCR–pMHC Immune Synapse",
        4,
        citation="Structural architecture reviewed in Mechanotransduction through T cell receptors, Exp Mol Med (2026), DOI: 10.1038/s12276-026-01639-w.",
    )
    add_card(s, 0.5, 1.18, 6.2, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/slide_cartoon_anatomy.jpg", 0.62, 1.30, 5.96, 5.40)

    add_card(s, 6.95, 1.18, 5.88, 5.65, title="How the Four Sequences Fit Together in 3D", accent=NAVY)
    add_sentences(s, 7.12, 1.75, 5.54, 4.90, [
        ("Peptide (8–11 amino acids):", "A short protein fragment chopped from a virus or tumor inside an antigen-presenting cell (APC) and displayed on its surface.", BLACK),
        ("HLA / MHC Class I Groove:", "The polymorphic host protein cradle that binds the peptide; HLA pseudosequence represents the residues lining this peptide-binding pocket.", BLACK),
        ("TCRalpha & TCRbeta Chains:", "Each T cell expresses a unique heterodimeric receptor formed by germline V/J genes and hypervariable CDR3 loops at the tip.", BLACK),
        ("Why CDR3 Loops Matter Most:", "TCR docks diagonally across the pMHC surface so CDR3alpha and CDR3beta directly contact the central peptide residues, whereas CDR1/2 mostly contact HLA helices.", NAVY),
        ("Why Germline V-Domain Assembly Was Needed:", "Public datasets often list only short CDR3 strings plus V/J gene names, so we reconstructed full V-domains with thimble before 3D folding.", BLACK),
    ], font_size=10.2, space_after=8)

    # =========================================================================
    # SLIDE 5: Biological Background II — Catch Bonds & Triggering
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 2 · Biological Background (2 / 3)",
        "Why Static Affinity (Kd) Fails: T-Cell Activation Is Mechanical",
        5,
        citation="Liu et al., Cell (2014) DOI: 10.1016/j.cell.2014.02.053; Sibener et al., Cell (2018); McKeithan, PNAS (1995); Notti et al., Nat Commun (2025) DOI: 10.1038/s41467-025-66939-7.",
    )
    add_card(s, 0.5, 1.18, 6.65, 5.65, title="Mechanical Catch Bond vs. Slip Bond Under Shear Force", accent=NAVY, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/slide_cartoon_catchbond.jpg", 0.62, 1.70, 6.41, 4.45)
    add_sentences(s, 0.68, 6.20, 6.30, 0.55, [
        "Left: Non-agonist bonds slip apart rapidly. Right: Agonists lock under ~10 pN shear, tightening the ~14 nm gap to exclude bulky CD45.",
    ], font_size=9.3)

    add_card(s, 7.38, 1.18, 5.45, 5.65, title="Biophysical Principles Guiding Our Features", accent=AMBER)
    add_sentences(s, 7.55, 1.75, 5.10, 4.90, [
        ("Binding != Activation:", "T cells can bind strongly to pMHC at rest yet stay silent; single-molecule and crystal studies show high-affinity non-agonists fail when pulled.", BLACK),
        ("Catch Bonds Under Shear Force:", "As the T cell pulls sideways via actin retrograde flow (~10 pN), agonist peptides hook into CDR3 to prolong bond lifetime, whereas decoys slip apart.", AMBER),
        ("Kinetic Proofreading & CD45 Exclusion:", "The bond must survive seconds while holding a narrow ~14 nm gap that physically excludes bulky ~50 nm CD45 phosphatases.", BLACK),
        ("Closed -> Open Transition:", "Recent cryo-EM (2025) shows ligand binding induces receptor extension required for signaling, meaning relevant physics lives in state transitions.", BLACK),
        ("Crucial Data Caveat:", "Public databases (VDJdb) record binding/specificity rather than force-clamp signaling, placing a natural ceiling on sequence-based predictability.", NAVY),
    ], font_size=10.0, space_after=7)

    # =========================================================================
    # SLIDE 6: Benchmark Design & The 4 Evaluation Pitfalls
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 2 · Benchmark & Evaluation Rules",
        "Strict Unseen-Peptide Split and Four Traps That Inflate Published Scores",
        6,
        citation="Benchmark design aligned with IMMREP25 (Richardson, Bradley, Meysman, Nielsen et al., bioRxiv 2026, DOI: 10.64898/2026.03.30.715276).",
    )
    add_card(s, 0.5, 1.18, 5.85, 2.75, title="Our VDJdb 2026-11-06 Benchmark & 5K Cohort", accent=NAVY)
    add_sentences(s, 0.68, 1.72, 5.50, 2.10, [
        ("Zero Epitope Leakage:", "577,795 total pairs (183 train vs 14 test peptides); single-linkage clustering guarantees every test peptide is >=5 edits away from all train peptides.", BLACK),
        ("Stratified 5,000-Complex Cohort (4,996 valid):", "Focused GPU budget on hard negatives: test n=1,857 (pos:within = 1:2 plus monitoring across) and train n=3,139 across 90 clusters (5 unseen-cluster CV folds).", BLACK),
    ], font_size=10.0, space_after=7)

    add_card(s, 0.5, 4.10, 5.85, 2.73, title="Why Negatives Must Be Split: within-HLA vs across-HLA", accent=AMBER)
    add_sentences(s, 0.68, 4.64, 5.50, 2.10, [
        ("Hard within-HLA Negatives:", "Swaps in a wrong TCR that originally bound a DIFFERENT peptide on the SAME HLA allele; HLA compatibility is already satisfied, testing true peptide recognition.", BLACK),
        ("Easy across-HLA Negatives:", "Pairs a TCR from HLA-B*08 with an HLA-A*02 peptide; models can score high merely by spotting germline V-gene vs MHC incompatibility.", BLACK),
        ("Shortcut Gap:", "Defined as auroc_across minus auroc_within; honest models keep this gap near zero.", AMBER),
    ], font_size=10.0, space_after=6)

    add_card(s, 6.58, 1.18, 6.25, 5.65, title="Four Mandatory Evaluation Disciplines (Never Violate)", accent=NAVY)
    add_sentences(s, 6.76, 1.75, 5.90, 4.95, [
        ("1. Never Report Pooled AUROC:", "Pooling across peptides lets models score >0.70 simply by ranking easy high-positive-rate peptides above others; always evaluate per-peptide macro AUROC and macro AUC_0.1.", BLACK),
        ("2. Separate within-HLA and across-HLA:", "A model that scores 0.70 across-HLA and 0.48 within-HLA has zero value for discriminating epitopes presented on a patient's target allele.", BLACK),
        ("3. Ban Test-Time Normalization:", "Applying Z-score or rank normalization per TCR or per peptide across the test batch leaks label proportions; fit all scalers strictly on train.", AMBER),
        ("4. Always Audit Pretrained Weights:", "Published checkpoints (released NetTCR-2.2: 0.756, ERGO-II VDJdb: 0.753, TULIP: 0.633) look strong because 13/14 of our test peptides sit 0–1 edits inside their public training data; on LTDEMIAQY (7 edits) they collapse.", AMBER),
    ], font_size=10.0, space_after=9)

    # =========================================================================
    # SLIDE 7: Baseline Audit — Sequence Models & pMHC-Only Collapse
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · Baseline Failure Audit",
        "28 Baseline Experiments: Sequence Generalization Collapse & pMHC Hashing",
        7,
        citation="Retrained official code: NetTCR-2.2 (Jensen & Nielsen, eLife 2024, DOI: 10.7554/eLife.93934); ERGO-II (Springer et al., Front Immunol 2021, DOI: 10.3389/fimmu.2021.664514).",
    )
    add_sentences(s, 0.5, 1.15, 12.33, 0.45, [
        ("Why Did We Rule Out Sequence-Only and pMHC-Only Pipelines?", "Across every major sequence architecture and even 94-D Boltz-2 pMHC-only geometry, models achieved near-perfect accuracy on seen training peptides yet collapsed on unseen test peptides.", BLACK),
    ], font_size=10.3)

    headers7 = ["Baseline Model (Full Test Split, 14 Unseen Peptides)", "Seen Peptide\nAUROC", "Unseen Macro\nAUROC", "Unseen\nwithin-HLA", "Failure Mechanism Observed"]
    rows7 = [
        ["M1 · Peptide + HLA Only (No TCR control)", "0.504", "0.500", "0.508", "Pure epitope/HLA prevalence baseline"],
        ["M2 · k-mer + Atchley LightGBM (864 feats)", "0.952", "0.563", "0.421", "High shortcut gap (+0.155) memorizing HLA"],
        ["M3/M4 · ESM-2 Frozen & Fine-tuned (35M/650M)", "0.937–0.939", "0.498–0.504", "0.348–0.399", "PLM embeddings memorize training peptides"],
        ["M5b · TULIP Transformer (retrained clean)", "0.613", "0.505", "0.501", "Released weights leak VDJdb (0.633 -> 0.505)"],
        ["M8/M10 · Interaction & NetTCR-style CNN", "0.935–0.937", "0.527–0.533", "0.390–0.391", "2D/1D motif filters fail beyond edit dist 4"],
        ["M14 · NetTCR-2.2 (authors' code, honest split)", "0.995 (val)", "0.527", "0.459", "AUC0.1 = 0.046 (below random 0.050)"],
        ["M16 · ERGO-II (authors' code, honest split)", "0.994 (val)", "0.495", "0.428", "AUC0.1 = 0.041 (zero unseen transfer)"],
        ["**M11b · pMHC-Only Boltz-2 Structure (No TCR)**", "**0.952**", "**0.500**", "**0.326**", "**Continuous geometry hashed peptide IDs**"],
    ]
    add_table(s, 0.5, 1.68, 12.33, 0.43, headers7, rows7, [4.25, 1.35, 1.45, 1.45, 3.83], highlight_rows={7: "amber"}, font_size=9.2)

    add_card(s, 0.5, 5.72, 12.33, 1.15, title="Critical Lesson for Teammates: Never Model pMHC Without TCR", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 0.70, 6.14, 11.9, 0.65, [
        "Adding 94 continuous 3D features of pMHC alone (SASA, rim, bulge) gave trees a high-cardinality floating-point fingerprint for each training peptide, driving within-HLA AUROC down to 0.326–0.371. Every structural feature must describe the joint 4-chain TCR–pMHC complex.",
    ], font_size=10.1)

    # =========================================================================
    # SLIDE 8: End-to-End 5,000-Complex Pipeline Architecture
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · Modeling Architecture",
        "End-to-End 4-Chain Boltz-2 Pipeline (5,000 Complexes × 5 Diffusion Seeds)",
        8,
        citation="Boltz-2 engine: Passaro S, Corso G, Wohlwend J, Barzilay R, Jaakkola T et al., bioRxiv (2025) DOI: 10.1101/2025.06.14.659707.",
    )
    add_sentences(s, 0.5, 1.16, 12.33, 0.46, [
        ("How the Pipeline Flows:", "Instead of predicting scores directly from raw text, we convert each 4-chain sequence quartet into a 5-seed structural ensemble and distill three interpretable physical streams.", BLACK),
    ], font_size=10.3)

    # 4 Stage Flow Cards horizontally
    stages = [
        ("Stage 1 · Input Assembly", NAVY, [
            ("Full V-Domains:", "thimble reconstructs complete TCRalpha and TCRbeta sequences from V/J genes and CDR3.", BLACK),
            ("Leakage-Free MSAs:", "Only HLA groove (Chain M) uses offline .a3m MSAs; TCR A, TCR B, and peptide P keep msa: empty.", BLACK),
            ("Quality Filter:", "4 pseudogene complexes with TRBV21-1*01 stop codons (*) automatically excluded (4,996 valid).", BLACK),
        ]),
        ("Stage 2 · Boltz-2 Folding", NAVY, [
            ("Full Quality:", "recycling_steps = 3, sampling_steps = 200, diffusion_samples = 5 (~21s/complex).", BLACK),
            ("25,000 Predicted PDBs:", "Folded 5,000 complexes (train 3,142, test 1,858) cleanly across multi-GPU cluster and local RTX 4090.", BLACK),
            ("Speed Benchmark:", "Tested r=2, s=100 (11.9s) with high mean correlation (0.93–0.98) for future scaling.", BLACK),
        ]),
        ("Stage 3 · Rich 3D Interface Streams", AMBER, [
            ("1. 3D RMSD, PDE & ΔSASA (M22):", "Kabsch MHC/Pep 3D RMSD, PDE error, buried SASA, H-bonds, and salt bridges (103d clean).", BLACK),
            ("2. Free-Energy & Crystals (M27/M12):", "Continuous vdW, Debye electrostatics, solvation (M27), plus STCRDab 3D energies.", BLACK),
            ("3. NMA & GPU Shear Pulling (M17b/M28):", "ANM ΔMSF stiffening + 75,000-trajectory GPU shear rupture simulations (std_*).", BLACK),
        ]),
        ("Stage 4 · Clean Ranking & Calibration", NAVY, [
            ("Remove Scaffold & Global Conf:", "Discard intrinsic A, B, M, global conf_score/complex_pde, and across-HLA negatives.", BLACK),
            ("Within-HLA Diff + TopPush (M30):", "Train pairwise differences strictly on (pos - within_neg) plus Asymmetric TopPush (AUC0.1).", BLACK),
            ("Result (8-Cluster 0.610–0.611):", "Zero CV->Test overfitting gap; 30-feature compressed version cuts shortcut_gap to +0.004.", BLACK),
        ]),
    ]
    for i, (st, acc, items) in enumerate(stages):
        x = 0.5 + i * 3.13
        add_card(s, x, 1.75, 2.94, 4.98, title=st, accent=acc)
        add_sentences(s, x + 0.14, 2.32, 2.66, 4.25, items, font_size=9.6, space_after=8)

    # =========================================================================
    # SLIDE 9: Idea 1 — STCRDab Empirical Contact Potential (M12 / M12_3D)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · Feature Design & Rationale (1 / 4)",
        "Idea 1: Zero-Parameter STCRDab Contact Potential (Sequence Prior & 3D Contacts)",
        9,
        citation="Inspired by TCRen: Karnaukhov VK, Shugay M et al., Nat Comput Sci 4:510–521 (2024) DOI: 10.1038/s43588-024-00653-0.",
    )
    add_card(s, 0.5, 1.18, 6.95, 2.65, title="Why We Added This Idea", accent=NAVY)
    add_sentences(s, 0.68, 1.72, 6.60, 2.00, [
        ("Core Hypothesis:", "If learned parameters overfit training epitopes, a zero-parameter physicochemical potential built purely from solved TCR–pMHC crystal structures cannot memorize VDJdb labels.", BLACK),
        ("How It Works:", "From 220 Class I complexes in STCRDab (3,423 heavy-atom contacts <=5.0 Å), we compute a 20x20 amino-acid log-odds energy e(a,b) = -log[f(a,b)/(f(a)f(b))] and chain-specific alpha/beta contact position maps.", BLACK),
    ], font_size=10.1, space_after=7)

    add_card(s, 0.5, 4.00, 6.95, 2.85, title="Sequence Prior vs 3D Energy — and an Honest Caveat", accent=AMBER)
    add_sentences(s, 0.68, 4.50, 6.60, 2.25, [
        ("Sequence Mode (M12b) vs 3D Ensemble Mode (M12_3D):", "Sequence M12b convolves CDR3a/b with an average position map; M12_3D instead evaluates that exact log-odds potential only on actual <5.0 Å 3D contacts across each Boltz-2 seed (mean & std).", BLACK),
        ("What Worked:", "On the full 14 test peptides, M12b alone reaches 0.545 macro AUROC with zero learned parameters and pairs nicely with 3D interface features.", BLACK),
        ("Important Audit Caveat:", "STCRDab includes crystal structures of GILGFVFTL and NLVPMVATV; excluding test homologs (Lev < 4, 14 crystals) drops standalone M12b from 0.545 to 0.520 (0.498 across 8 clusters). Thus M12 works best as a fast filter or complement, not alone.", AMBER),
    ], font_size=9.8, space_after=6)

    add_card(s, 7.68, 1.18, 5.15, 5.67, title="Predicted 3D Contacts (<5.0 Å) in C00028", accent=NAVY, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/03_interface_contacts_C00028.png", 7.82, 1.72, 4.87, 4.45)
    add_sentences(s, 7.85, 6.26, 4.82, 0.52, [
        "Orange: CDR3 loops; red sticks: peptide; dashed yellow: <5.0 Å contacts scored by STCRDab energy.",
    ], font_size=9.2)

    # =========================================================================
    # SLIDE 10: Idea 2 — Boltz-2 4-Chain 5-Seed Ensembles
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · Feature Design & Rationale (2 / 4)",
        "Idea 2: Why Fold 5 Diffusion Seeds Instead of 1 Static Snapshot?",
        10,
        citation="Ensemble philosophy: Lyudovyk O, Levine JA, Greenbaum BD et al. (enFoldX), bioRxiv (2026) DOI: 10.64898/2026.07.14.738340.",
    )
    add_card(s, 0.5, 1.18, 12.33, 1.55, title="Why We Added 5-Seed Diffusion Ensembles", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 0.70, 1.72, 11.9, 0.92, [
        ("Hypothesis:", "A single top-ranked predicted structure hides conformational uncertainty; if a TCR truly catches a peptide, multiple independent Boltz-2 seeds should converge reproducibly onto the same docked CDR3–peptide interface, giving low cross-seed variance (std).", BLACK),
        ("Pilot Confirmation (n=315 test):", "Moving from 1 static structure (M13a: 0.492) -> 5-seed mean+std Ridge (M13b: 0.516) -> 3-model ensemble (M13c: 0.540, AUC0.1 = 0.160) confirmed ensemble variance carries real physical signal.", BLACK),
    ], font_size=10.1, space_after=6)

    add_card(s, 0.5, 2.90, 6.02, 3.92, title="Positive Activator (C00028): Tight 5-Seed Alignment", accent=NAVY, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/01_ensemble_POS_C00028.png", 0.65, 3.42, 5.72, 2.80)
    add_sentences(s, 0.68, 6.28, 5.68, 0.48, [
        "Across 5 seeds, MHC helices stay rigid while CDR3alpha/beta loops converge tightly onto the peptide groove.",
    ], font_size=9.3)

    add_card(s, 6.81, 2.90, 6.02, 3.92, title="Hard Negative (C00040, within-HLA): Loop Spread", accent=AMBER, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/02_ensemble_NEG_C00040.png", 6.96, 3.42, 5.72, 2.80)
    add_sentences(s, 6.99, 6.28, 5.68, 0.48, [
        "Despite matching the same HLA allele, mismatched CDR3 loops fail to lock and splay apart across seeds (higher std).",
    ], font_size=9.3)

    # =========================================================================
    # SLIDE 11: Idea 3 — NMA Spring-Network Stiffening
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · Feature Design & Rationale (3 / 4)",
        "Idea 3: Spring Stiffening (NMA) & GPU Shear-Force Catch-Bond Pulling",
        11,
        citation="ANM: Atilgan et al., Biophys J (2001) DOI: 10.1016/S0006-3495(01)76033-X; PPI ΔMSF: Rodrigues et al. (mmCSM-PPI), NAR (2021) DOI: 10.1093/nar/gkab273; GPU pulling: src/m28_shear_catchbond.py.",
    )
    add_card(s, 0.5, 1.18, 6.90, 5.65, title="Why NMA & Direct GPU Shear Pulling Proxy Catch Bonds", accent=NAVY)
    add_sentences(s, 0.68, 1.75, 6.54, 4.95, [
        ("ANM Spring Stiffening (M17b, 30 ms/struct):", "Solving bound vs. unbound 3N x 3N C-alpha Hessians (Rc=15 Å, 6 zero modes removed) measures whether CDR3–peptide 5 Å contacts stiffen (ΔMSF < 0) and resist shear vs. normal compliance.", BLACK),
        ("GPU Shear-Force Pulling Simulation (M28, 75,000 trajectories):", "In 694 s on RTX 4090, we anchored the MHC groove on all 25,000 structures and pulled peptides along +/- N->C shear and normal peel axes to extract rupture work, f_rupt50, strain, and peel lift.", NAVY),
        ("Why 5-Seed Consistency (std_*) Matters:", "Just as static confidence std predicts locking, low cross-seed variance of rupture force (-std_shear_f_rupt50_max) and work (-std_shear_work_max) cleanly separates activators inside within-HLA.", BLACK),
        ("Validated Gain (M29b, Train-Only Selected):", "Adding train-selected M27 physics + M28 std-shear invariants lifts 14p to 0.611, 8-Cluster to 0.611, and within-HLA to 0.590 (residLen 6-Far 0.601, gap +0.006).", AMBER),
    ], font_size=9.7, space_after=7)

    add_card(s, 7.63, 1.18, 5.20, 5.65, title="Interface Stiffening Mapped on C00028 (NMA ΔMSF)", accent=AMBER, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/04_nma_stiffening_C00028.png", 7.78, 1.72, 4.90, 4.25)
    add_sentences(s, 7.82, 6.08, 4.82, 0.68, [
        ("Blue = Stiffened (ΔMSF < 0):", "CDR3 tips and central peptide lose thermal fluctuation upon complexation, whereas outer TCR framework loops stay flexible (red).", BLACK),
    ], font_size=9.3)

    # =========================================================================
    # SLIDE 12: Idea 4 — Shallow Ensembles, Ranking Loss & 2-Stage Funnel
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · Feature Design & Rationale (4 / 4)",
        "Idea 4: Degrees-of-Freedom Control, Within-HLA Ranking & GNN Diagnostics",
        12,
        citation="Ranking, pMHC delta, and GNN diagnostics implemented in src/m19_ranking_funnel.py, src/m23_stage1_eval.py, src/m25b_train_gnn.py, and src/m30_roadmap3_diff_compact.py.",
    )
    add_card(s, 0.5, 1.18, 5.95, 2.75, title="Why Shallow Models + Explicit Invariants Beat GNNs", accent=NAVY)
    add_sentences(s, 0.68, 1.72, 5.60, 2.10, [
        ("GNN Memorization Trap (M25b):", "Even with scaffold stripped, a 5-seed interface GNN with 10-D Atchley amino-acid node features overfits 90 train epitopes (0.673 CV -> 0.463 8-Cluster, 0.441 6-Far).", BLACK),
        ("Pure Physics GNN Limit (M25c):", "Removing Atchley stops memorization (0.502 CV) yet lags explicit ΔSASA, Kabsch RMSD, and PDE invariants (0.464 vs 0.610) at n=3,139 train.", BLACK),
    ], font_size=9.7, space_after=7)

    add_card(s, 6.70, 1.18, 6.13, 2.75, title="Within-HLA Difference & TopPush Loss (M30)", accent=AMBER)
    add_sentences(s, 6.88, 1.72, 5.78, 2.10, [
        ("Drop across-HLA Shortcuts in Training:", "Training exclusively on (pos, within-HLA neg) pairs plus antisymmetric (x_pos - x_within) difference loss removes HLA-mismatch bias.", BLACK),
        ("Direct 5K Gain (M30):", "Without adding extra features to Ext_Clean 103d, switching to withinOnly_rank boosts 6-Far (0.601 -> 0.605), within-HLA (0.583 -> 0.590), and cuts shortcut_gap (+0.041 -> +0.023).", AMBER),
    ], font_size=9.7, space_after=7)

    add_card(s, 0.5, 4.10, 12.33, 2.73, title="What About Unbound pMHC Delta (M24) and 2-Stage Funnel?", accent=NAVY, bg_color=LIGHT_BG)
    add_sentences(s, 0.70, 4.60, 11.9, 2.10, [
        ("Unbound pMHC Folding (M24, 142 unique pMHCs):", "Comparing bound TCR–pMHC against unbound pMHC confirms real induced-fit physics (+ratio_plddt_P = 0.560 within-HLA) and suppresses shortcut_gap (+0.001 to +0.013), though baseline diversity across 142 pMHCs keeps overall 8-Cluster slightly lower (0.597 vs 0.610).", BLACK),
        ("2-Stage Funnel (M20):", "Fast STCRDab contact screening saves ~31% GPU folding compute, though keep >=70–80% when screening non-STCRDab targets to preserve recall.", BLACK),
    ], font_size=9.8, space_after=7)

    # =========================================================================
    # SLIDE 13: Breakthrough — Scaffold Removal (156 dropped -> 108 retained)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 5,000-Complex Breakthrough Trajectory",
        "From Scaffold Overfitting (0.52) to 3D Interface Physics & Within-Diff (0.61)",
        13,
        citation="Aligned with McMaster et al., bioRxiv (2026) DOI: 10.64898/2026.07.08.737208; full breakdown in M23b_stage1_ablation.csv, M29b_compact_check.csv, and M30_roadmap3_summary.csv.",
    )
    add_card(s, 0.5, 1.18, 7.20, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_scaffold_ablation.png", 0.62, 1.32, 6.96, 5.36)

    add_card(s, 7.92, 1.18, 4.91, 2.65, title="Why Dropping Global Confidence + Scaffold Worked", accent=AMBER)
    add_sentences(s, 8.10, 1.72, 4.55, 2.00, [
        ("Scaffold & Global Conf Noise:", "Intrinsic TCR/HLA scores and global conf_score/complex_pde inflate CV (0.700) yet stall unseen test (0.502–0.548).", BLACK),
        ("Clean 3D Physics Leap (M22/M23):", "Replacing them with Kabsch 3D RMSD, PDE uncertainty, buried ΔSASA, and chemical contacts lifts 8-Cluster to 0.607–0.611 and 6-Far to 0.601–0.603.", BLACK),
    ], font_size=9.6, space_after=6)

    add_card(s, 7.92, 3.98, 4.91, 2.85, title="Adding Free-Energy, Shear Pulling & Within-Diff", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.10, 4.52, 4.55, 2.20, [
        ("Single-Feature Physics Drivers:", "-rmsd3d_pep_cdr3a_mean (0.594), -mean_e_tcr_P_vdw_attr (0.575), and -std_rev_work_rupt (0.571) all work inside within-HLA.", BLACK),
        ("Zero Overfitting Gap:", "Both M29b (+11 train-selected Phys/Shear -> 8cl 0.611) and M30 (withinOnly_rank 103d -> 6-Far 0.605, within 0.590) achieve Test > CV.", NAVY),
    ], font_size=9.6, space_after=6)

    # =========================================================================
    # SLIDE 14: Confounder Audit
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · Statistical Audit & Scientific Integrity",
        "Audit Exposes Length Traps — Final 3D Models Survive All Strict Controls",
        14,
        citation="All audit metrics stored in results/M21_final_summary.csv, M29b_compact_check.csv, M30_roadmap3_summary.csv, and M30_roadmap3_audit.json.",
    )
    add_card(s, 0.5, 1.18, 7.35, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_audit_comparison.png", 0.62, 1.32, 7.11, 5.36)

    add_card(s, 8.05, 1.18, 4.78, 2.72, title="Confounder: NLV Cluster + CDR3alpha Length", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 8.22, 1.72, 4.44, 2.08, [
        ("Why -len(CDR3alpha) Scored 0.622:", "7/14 test peptides are NLVPMVATV mutants with shorter public CDR3alpha loops, inflating raw 14p averages and half of Zero-ML 6-std (0.619 -> 0.504 on 6-Far).", BLACK),
        ("Collapse on Hard Checks:", "Length-only crashes to 0.520 (8-Cluster) and 0.500 (6-Far), proving 14p alone cannot validate true generalization.", BLACK),
    ], font_size=9.5, space_after=6)

    add_card(s, 8.05, 4.05, 4.78, 2.78, title="Proof That Final M29b & M30 Signals Are Real", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.22, 4.58, 4.44, 2.15, [
        ("Survives Length Residualization:", "After linearly removing CDR3a/b length per peptide, M30 Within-Diff 103d still scores 0.599 (8-Cluster) and 0.600 (6-Far), while M29b 114d scores 0.607 / 0.601 with gap +0.006.", BLACK),
        ("Lowest Bias + Highest Controlled Coef:", "Compact 30d gets shortcut_gap +0.004 and within-HLA beta = +0.484 (controlling peptide, V-genes, and lengths); Within-Diff 103d gets beta = +0.366.", NAVY),
    ], font_size=9.4, space_after=6)

    # =========================================================================
    # SLIDE 15: Full 5,000-Complex Scorecard
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · Comprehensive Verification Table",
        "Complete 5,000-Complex Scorecard (n = 1,857 Unseen Test Pairs, M1–M30)",
        15,
        citation="All models evaluated identically on the 4,996-complex valid cohort (n=3,139 train, n=1,857 test) with zero test-time normalization (M21, M23b, M29b, M30).",
    )
    add_sentences(s, 0.5, 1.15, 12.33, 0.44, [
        ("Complete Progression Across Experiments:", "Every metric is audited on 14-Peptide, 8-Cluster, doubly-unseen 6-Far non-A*02, within-HLA, and shortcut_gap.", BLACK),
    ], font_size=10.2)

    h15 = ["Model / Ablation", "Feats", "14-Pep\nAUROC (AUC0.1)", "8-Cluster\nAUROC (AUC0.1)", "6-Far Non-A*02\nAUROC (AUC0.1)", "within-HLA", "Shortcut Gap"]
    r15 = [
        ["**M30 Within-Diff + Ranking (103d Flagship)**", "103", "**0.610 (0.141)**", "**0.610** (0.132)", "**0.605** (0.117)", "**0.590**", "+0.023"],
        ["**M29b +Train-Sel Phys/Shear (114d)**", "114", "**0.611** (0.115)", "**0.611** (0.129)", "0.597 (0.114)", "**0.590**", "+0.029"],
        ["**M23 Ext_Full / Ext_Clean (3D+SASA+Rank)**", "111/103", "0.599–0.604", "**0.607–0.611** (0.138)", "0.601–0.603 (**0.129**)", "0.583–0.588", "+0.028–+0.041"],
        ["M29b 114d + Length Resid. (diag.)", "114", "0.593 (0.104)", "0.607 (0.130)", "0.601 (0.122)", "0.593", "**+0.006**"],
        ["**M30 Compact 30d HybridDiff (Lowest Bias)**", "30", "0.573 (0.107)", "0.596 (0.126)", "0.579 (0.079)", "0.572", "**+0.004**"],
        ["M24 Ext + 142 pMHC Delta (Rank)", "121", "0.599 (0.112)", "0.597 (0.121)", "0.592 (0.111)", "0.582", "+0.013"],
        ["M21 Gen-1 Scaffold-Removed Interface", "109", "0.565 (0.127)", "0.570 (0.115)", "0.545 (0.087)", "0.560", "-0.002"],
        ["Zero-ML 6-std + 0.3*M12b (train-scaled)", "0", "0.619 (0.123)", "0.565 (0.101)", "0.504 (0.042)", "0.576", "+0.005"],
        ["M13c Full Boltz-2 Ensemble (w/ scaffold)", "212", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533", "+0.007"],
        ["Scaffold Only (156d) / Length Only (-lenA)", "156/1", "0.502 / 0.622", "0.520 / 0.520", "0.519 / 0.500", "0.515 / 0.582", "-0.010 / -0.042"],
        ["M25b/c 5-Seed Interface GNN (Atchley / Pure)", "—", "0.503 / 0.344", "0.463 / 0.464", "0.441 / 0.485", "0.483 / 0.424", "+0.030 / +0.008"],
        ["ERGO-II / NetTCR-2.2 / ESM-2 (Sequence)", "—", "0.497–0.529", "0.471–0.523", "0.464–0.517", "0.471–0.506", "-0.008–+0.063"],
    ]
    add_table(s, 0.5, 1.65, 12.33, 0.39, h15, r15, [3.83, 0.77, 1.63, 1.65, 1.72, 1.33, 1.40], highlight_rows={0: "navy", 1: "navy", 2: "navy", 4: "navy", 9: "amber"}, font_size=8.6)

    # =========================================================================
    # SLIDE 16: Teammate Launchpad & Next Modeling Directions
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 5 · Teammate Launchpad & Roadmap",
        "Where to Start in the Repo and Highest-Leverage Next Ideas to Win",
        16,
        citation="Compare state of art: IMMREP25 top unseen macro AUC0.1 = 0.60 (Richardson et al., bioRxiv 2026); Woods, Altin et al., Sci Adv (2026) DOI: 10.1126/sciadv.aef5674.",
    )
    add_card(s, 0.5, 1.18, 5.20, 5.65, title="Quick-Start Files in /data/work/dream", accent=NAVY)
    add_sentences(s, 0.68, 1.74, 4.84, 4.95, [
        ("Read First (docs/):", "README.md, docs/01..04, OVERNIGHT_PROGRESS.md, and IMPROVEMENT_ROADMAP.md explain every experiment.", BLACK),
        ("Reproduce Flagship Models:", "Run python src/m30_roadmap3_diff_compact.py (withinOnly 103d -> 0.610) or src/m29b_compact_check.py (114d -> 0.611).", BLACK),
        ("Precomputed 5K Physics Tables:", "Load extra_3d_features_5k.csv (112 cols), physics_energy_5k.csv (65 cols), shear_catchbond_5k.csv (61 cols), and nma_features_5k.csv directly.", BLACK),
        ("5-Fold Cluster CV Discipline:", "Tune all hyperparameters strictly inside the 5 unseen-cluster cv_fold splits (n=3,139) before touching test (n=1,857).", NAVY),
    ], font_size=9.7, space_after=8)

    add_card(s, 5.95, 1.18, 6.88, 5.65, title="Next High-Leverage Directions Beyond 0.61 (Roadmap #4 & #5)", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 6.13, 1.74, 6.52, 4.95, [
        ("1. Multi-Generator Cross-Validation (Roadmap #4a):", "Run AlphaFold 3 or Chai-1 on top candidates (especially NLV* & KLGGALQAK bottlenecks) to measure cross-model RMSD agreement—IMMREP25 reached 0.60 AUC0.1 using stronger co-folding.", BLACK),
        ("2. Unbound TCR(A+B) Pre-Alignment & Induced Fit (Roadmap #4b):", "Just as we folded 142 unique pMHCs, folding unbound TCRs quantifies CDR3 loop pre-organization vs. induced-fit entropy cost upon peptide engagement.", BLACK),
        ("3. Non-A*02 HLA Diversity & Activation Assays (Roadmap #5):", "Expand 5K folding budget toward non-A*02 alleles and IEDB functional activation datasets to break the 90-cluster training ceiling.", NAVY),
        ("4. Combine Within-Diff 103d + Compact Phys/Shear:", "Fuse withinOnly_rank (M30) directly with train-selected M27/M28 invariants while keeping shortcut_gap < 0.01.", BLACK),
    ], font_size=9.7, space_after=8)

    prs.save(OUT_PPTX)
    print(f"Saved 16-slide PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    build()
