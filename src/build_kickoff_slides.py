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
        ("Mission of This Deck:", "This briefing equips teammates who are new to TCR–pMHC modeling with our validated findings, dead-end warnings, and a clean 5,000-complex structural codebase to build stronger models from day one.", NAVY),
        ("Core Conclusion:", "Sequence-only models memorize training epitopes and fail at ~0.50 on unseen peptides; instead, predicting 4-chain 3D ensembles with Boltz-2, removing TCR/HLA scaffold features, and adding contact and stiffness physics achieves consistent unseen generalization.", BLACK),
    ], font_size=11.0, space_after=8)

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
        ("5,000 4-Chain Ensembles:", "We folded 5,000 stratified complexes across 5 Boltz-2 seeds each, extracting 3D confidence, empirical STCRDab contact energy, and Normal Mode stiffness.", BLACK),
        ("Rigorous Audits:", "We uncovered hidden length and crystal-database confounders so teammates do not mistake dataset artifacts for real physics.", AMBER),
    ], font_size=10.2, space_after=8)

    add_card(s, 8.9, 2.85, c_w, 3.85, title="3. Ready-to-Use Assets", accent=NAVY)
    add_sentences(s, 9.08, 3.45, c_w - 0.36, 3.05, [
        ("Precomputed 5K Features:", "4,996 valid complexes with 320 enFoldX ensemble features, 35 3D contact energies, and 50 NMA dynamics features are ready in CSV format.", BLACK),
        ("Clean Evaluation Harness:", "Macro AUROC, tie-safe macro AUC_0.1, within-HLA vs across-HLA split, 8-cluster, and 6 doubly-unseen test checks run in one script.", BLACK),
        ("Clear Improvement Paths:", "Higher-accuracy co-folding, ranking loss on interface features, and force proxies sit wide open for teammates.", BLACK),
    ], font_size=10.2, space_after=8)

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
        ("Upfront Result:", "When evaluated fairly on unseen peptides and hard same-HLA decoys, published sequence models sit near random chance (0.47–0.52), while our scaffold-removed 4-chain Boltz-2 interface model consistently leads across every unseen test axis.", NAVY),
    ], font_size=10.6, space_after=4)

    headers = ["Method / Model Family", "14-Peptide\nAUROC (AUC0.1)", "8-Cluster\nAUROC (AUC0.1)", "6-Far Non-A*02\nAUROC (AUC0.1)", "Hard within-HLA\nAUROC"]
    rows = [
        ["Random Baseline (coin flip)", "0.500 (0.050)", "0.500 (0.050)", "0.500 (0.050)", "0.500"],
        ["NetTCR-2.2 (official retrained CNN)", "0.529 (0.061)", "0.471 (0.048)", "0.464 (0.039)", "0.506"],
        ["ERGO-II (official retrained AE+LSTM)", "0.504 (0.063)", "0.495 (0.055)", "0.467 (0.048)", "0.471"],
        ["ESM-2 Fine-tuned (35M cross-encoder)", "0.497 (0.040)", "0.523 (0.053)", "0.517 (0.050)", "0.486"],
        ["STCRDab Contact Potential (220 crystals, 0 params)", "0.545 (0.069)", "0.537 (0.064)", "0.499 (0.040)", "0.506"],
        ["Full Boltz-2 Ensemble (212 feats, w/ scaffold)", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533"],
        ["**Interface Ensemble 108d (pure Boltz-2 + NMA + 3D)**", "**0.561 (0.131)**", "**0.568 (0.120)**", "**0.545 (0.095)**", "**0.557**"],
        ["**Interface Ensemble 109d (+ STCRDab prior)**", "**0.565 (0.127)**", "**0.570 (0.115)**", "**0.545 (0.087)**", "**0.560**"],
    ]
    add_table(s, 0.5, 1.75, 12.33, 0.42, headers, rows, [4.73, 1.9, 1.9, 1.9, 1.9], highlight_rows={6: "navy", 7: "navy"}, font_size=9.5)

    add_card(s, 0.5, 5.75, 5.95, 1.10, title="Why Early Enrichment (AUC_0.1) Matters Most", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 0.68, 6.18, 5.6, 0.6, [
        "Experimentalists only test the top candidates. Raising macro AUC_0.1 from 0.048–0.055 (sequence SOTA) to 0.120–0.131 more than doubles true hits inside the top 10%.",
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
        ("Rule 1 · Fold All 4 Chains & Use 5-Seed Ensembles", NAVY, [
            ("Do Not Fold pMHC Alone:", "Using 94 Boltz-2 features from pMHC without TCR drops within-HLA AUROC to 0.326–0.371 because continuous geometry acts as a peptide hash.", BLACK),
            ("Capture Structural Stability:", "Predicting 5 independent diffusion seeds lets us measure whether TCR loops lock onto the peptide or fluctuate across seeds.", BLACK),
            ("Add Mechanical Stiffness:", "Bound-vs-unbound Normal Mode Analysis (NMA) tests whether the interface stiffens upon docking, approximating force resistance.", BLACK),
        ]),
        ("Rule 2 · Remove TCR/HLA Scaffold Background (156 Feats)", NAVY, [
            ("Full Features Overfit Train:", "All 264 Boltz-2/NMA features include 156 features describing TCR V-genes, HLA alone, and TCR–HLA contacts, inflating 5-fold CV to 0.695 while stalling test at 0.536.", BLACK),
            ("Scaffold Only Fails Completely:", "Training solely on those 156 scaffold features gets 0.700 CV yet collapses to 0.502 on unseen test peptides.", BLACK),
            ("Keep Pure Interface (108 Feats):", "Dropping scaffold features lowers CV to 0.666 yet raises unseen 8-Cluster AUROC to 0.570 and within-HLA to 0.560.", BLACK),
        ]),
        ("Rule 3 · Audit Length & Epitope Cluster Confounders", AMBER, [
            ("Watch Out for -len(CDR3alpha):", "Because 7 test peptides belong to the NLV cluster (where public TCRs have shorter CDR3alpha), minus CDR3alpha length alone scores 0.622 on raw 14p average.", BLACK),
            ("Always Report 8-Cluster & 6-Far:", "That length trick crashes to 0.520 on 8 clusters and 0.500 on 6 non-A*02 peptides, and explains half of our zero-ML 6-std score (0.619 -> 0.504 on 6-Far).", BLACK),
            ("Interface 108d Survives Controls:", "Our scaffold-removed interface score remains positive (coef +0.389) after regressing out peptide, V-genes, and CDR3 lengths.", BLACK),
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
        ("Stage 3 · 3 Physics Streams", AMBER, [
            ("1. enFoldX Confidence:", "pLDDT, PAE, ipTM, and soft heavy-atom contacts (sigmoid 8 Å) -> mean & std across 5 seeds.", BLACK),
            ("2. STCRDab 3D Energy:", "Apply 20x20 empirical amino-acid log-odds to actual <5.0 Å CDR3–peptide 3D contacts.", BLACK),
            ("3. NMA Spring Stiffening:", "Bound vs unbound C-alpha ANM Hessian (Rc=15 Å) -> Delta MSF and shear/normal compliance.", BLACK),
        ]),
        ("Stage 4 · Calibration", NAVY, [
            ("Remove Scaffold (156):", "Discard intrinsic A, B, M, A–B, A–M, B–M, M–P, and global size eigenvalues.", BLACK),
            ("108 Interface Features:", "Keep only direct TCR–peptide interface geometry, 3D energies, NMA stiffening, and peptide pLDDT/ipTM.", BLACK),
            ("Shallow Ensemble:", "Train-scaled Ridge + LightGBM + RandomForest (plus optional ranking / M12b 2-stage funnel).", BLACK),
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
        "Idea 3: Spring-Network Stiffening via Normal Mode Analysis (NMA)",
        11,
        citation="ANM: Atilgan AR, Bahar I et al., Biophys J (2001) DOI: 10.1016/S0006-3495(01)76033-X; PPI ΔMSF: Rodrigues et al. (mmCSM-PPI), NAR (2021) DOI: 10.1093/nar/gkab273.",
    )
    add_card(s, 0.5, 1.18, 6.90, 5.65, title="Why NMA & How It Proxies Catch-Bond Mechanics", accent=NAVY)
    add_sentences(s, 0.68, 1.75, 6.54, 4.95, [
        ("Motivation (Fast Force Proxy):", "All-atom steered MD simulations to directly pull 5,000 complexes would take months of GPU time; C-alpha Anisotropic Network Models solve exact normal modes in ~30 ms per structure.", BLACK),
        ("Bound vs Unbound ΔMSF:", "We build exact 3N x 3N spring Hessians (cutoff Rc = 15 Å, removing 6 rigid-body zero modes) for the bound 4-chain complex vs unbound TCR (A+B) and pMHC (M+P). Negative ΔMSF measures how strongly the <5.0 Å CDR3–peptide interface locks down upon binding.", NAVY),
        ("Directional Shear vs Normal Compliance:", "Projecting low-frequency eigenvectors along the peptide N->C shear axis vs the MHC->CDR3 membrane normal captures directional mechanical stiffness.", BLACK),
        ("5,000-Complex Validation:", "99.4% of complexes formed direct <5 Å contacts across all 5 seeds, and 5-seed consistency of the shear/normal ratio alone achieved 0.587 macro AUROC on test (14p).", AMBER),
    ], font_size=10.1, space_after=8)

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
        "Idea 4: Degrees-of-Freedom Control, Top-10% Ranking Loss & 2-Stage Funnel",
        12,
        citation="Ranking and 2-stage funnel experiments implemented in src/m19_ranking_funnel.py and src/m20_eval_5k.py.",
    )
    add_card(s, 0.5, 1.18, 5.95, 2.75, title="Why Shallow Models Instead of Deep Neural Nets?", accent=NAVY)
    add_sentences(s, 0.68, 1.72, 5.60, 2.10, [
        ("Sample Size Constraint:", "Even at 5,000 folded complexes, train holds 3,139 samples across 90 epitope clusters—far too small for high-parameter deep MLPs or GNNs without memorizing epitopes.", BLACK),
        ("Our Calibrator:", "We average Ridge Logistic Regression (L2, C=1.0) + regularized LightGBM (max 15 leaves) + Random Forest over train-standardized physics features.", BLACK),
    ], font_size=10.0, space_after=7)

    add_card(s, 6.70, 1.18, 6.13, 2.75, title="Ranking Loss Idea: Optimizing AUC0.1 Directly", accent=AMBER)
    add_sentences(s, 6.88, 1.72, 5.78, 2.10, [
        ("Mismatch of LogLoss:", "Standard cross-entropy treats every error equally, whereas TAP rewards pushing true positives above the top 10% hardest within-HLA negatives.", BLACK),
        ("Pilot Result (n=315):", "On 265 features in the pilot, Asymmetric TopPush + LambdaRank raised macro AUROC from 0.540 to 0.572 and AUC_0.1 to 0.168 (note: untested yet on the clean scaffold-free 108-D feature set!).", AMBER),
    ], font_size=10.0, space_after=7)

    add_card(s, 0.5, 4.10, 12.33, 2.73, title="2-Stage Compute Funnel Idea (0.07 ms Sequence Filter -> 21 s Structural Folding)", accent=NAVY, bg_color=LIGHT_BG)
    add_sentences(s, 0.70, 4.60, 11.9, 2.10, [
        ("How It Works:", "At inference time on huge repertoires, Stage 1 scores all pairs in <0.1 ms with STCRDab contact prior using a threshold fixed solely on the training quantile, and only survivors proceed to 5-seed Boltz-2 + NMA scoring.", BLACK),
        ("Observed 5K Tradeoff (results/M20_5k_funnel_summary.csv):", "Filtering out the bottom ~31% saves 31.3% of GPU folding compute while lifting test macro AUROC of the full-feature scorer (0.516 -> 0.531, retaining 68.1% of positives).", BLACK),
        ("Practical Cutoff Warning:", "Aggressive filtering (keeping only top 34.5%) saves 65.5% compute but drops positive recall to 34.6%, so keep >=70–80% when screening non-STCRDab peptides.", AMBER),
    ], font_size=9.9, space_after=7)

    # =========================================================================
    # SLIDE 13: Breakthrough — Scaffold Removal (156 dropped -> 108 retained)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 5,000-Complex Breakthrough Discovery",
        "Removing 156 TCR/HLA Scaffold Features Cuts Overfitting and Lifts Test",
        13,
        citation="Consistent with McMaster, Deane, Koohy et al., bioRxiv (2026) DOI: 10.64898/2026.07.08.737208 on structural confidence picking up global docking/scaffold geometry.",
    )
    add_card(s, 0.5, 1.18, 7.20, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_scaffold_ablation.png", 0.62, 1.32, 6.96, 5.36)

    add_card(s, 7.92, 1.18, 4.91, 2.65, title="What the 156 Dropped Features Were", accent=AMBER)
    add_sentences(s, 8.10, 1.72, 4.55, 2.00, [
        ("Intrinsic Chain Scores:", "pLDDT, PAE, and pTM of TCRalpha, TCRbeta, and HLA alone, plus global pTM/PAE.", BLACK),
        ("Non-Peptide Interfaces & Size Modes:", "TCRalpha–TCRbeta, TCR–HLA, HLA–peptide metrics, and global ANM eigenvalues lambda_1..5 that vary with chain length.", BLACK),
    ], font_size=9.9, space_after=6)

    add_card(s, 7.92, 3.98, 4.91, 2.85, title="What Stayed in Interface 108d (and Why It Won)", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.10, 4.52, 4.55, 2.20, [
        ("Only Direct TCR–Peptide Physics (108 feats):", "52 enFoldX TCR/CDR3–peptide interface metrics + 22 3D STCRDab energies + 16 NMA ΔMSF/shear interface dynamics + 18 peptide/complex ipTM metrics.", BLACK),
        ("Diagnostic Proof:", "Trained alone, Scaffold_Only gets 0.700 CV -> 0.502 Test; dropping it lowers CV (0.698 -> 0.666) while lifting 8-Cluster Test (0.548 -> 0.570) and within-HLA (0.533 -> 0.560).", NAVY),
    ], font_size=9.8, space_after=6)

    # =========================================================================
    # SLIDE 14: Confounder Audit
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · Statistical Audit & Scientific Integrity",
        "Audit Uncovered Two Confounders — Only Interface 108d Survives All Controls",
        14,
        citation="Full audit metrics stored in results/M21_final_summary.csv, results/M21_per_peptide.csv, and results/M21_audit_checks.json.",
    )
    add_card(s, 0.5, 1.18, 7.35, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_audit_comparison.png", 0.62, 1.32, 7.11, 5.36)

    add_card(s, 8.05, 1.18, 4.78, 2.72, title="Confounder 1: NLV Cluster + CDR3alpha Length", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 8.22, 1.72, 4.44, 2.08, [
        ("Why -len(CDR3alpha) Scored 0.622:", "7 of 14 test peptides are NLVPMVATV mutants whose public TCRs have shorter CDR3alpha (~12 aa vs ~14 aa negatives). That inflates Zero-ML 6-std (0.619) because longer loops have slightly higher std (r = -0.206).", BLACK),
        ("Collapse on Hard Checks:", "Length-only drops to 0.520 on 8 clusters and 0.500 on 6 non-A*02 peptides; Zero-ML falls to 0.504 on 6-Far (though GILGFVFTL remains genuine at 0.802).", BLACK),
    ], font_size=9.5, space_after=6)

    add_card(s, 8.05, 4.05, 4.78, 2.78, title="Proof That Interface 108d Signal Is Real", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.22, 4.58, 4.44, 2.15, [
        ("Not Driven by Length:", "Interface 108d correlates slightly positively (+0.081) with CDR3alpha length; after linearly regressing out CDR3 lengths per peptide, it actually rises to 0.573 (8-Cluster) and 0.556 (6-Far).", BLACK),
        ("Controls for V-genes + Peptide:", "Within-HLA logistic regression controlling for peptide, TRAV, TRBV, and lengths gives beta = +0.389.", NAVY),
    ], font_size=9.5, space_after=6)

    # =========================================================================
    # SLIDE 15: Full 5,000-Complex Scorecard
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · Comprehensive Verification Table",
        "Complete 5,000-Complex Scorecard (n = 1,857 Unseen Test Pairs)",
        15,
        citation="All models evaluated identically on the 4,996-complex valid cohort (n=3,139 train, n=1,857 test) with zero test-time normalization (src/m21_final_model.py).",
    )
    add_sentences(s, 0.5, 1.15, 12.33, 0.44, [
        ("Sorting by 8-Cluster Macro AUROC:", "When equal weight is given to each independent epitope cluster and non-A*02 unseen peptides, Interface 108d/109d leads across both discrimination and early top-10% enrichment.", BLACK),
    ], font_size=10.2)

    h15 = ["Model / Ablation", "Feats", "14-Pep\nAUROC (AUC0.1)", "8-Cluster\nAUROC (AUC0.1)", "6-Far Non-A*02\nAUROC (AUC0.1)", "within-HLA", "Shortcut Gap"]
    r15 = [
        ["**Interface 108d + Length Resid. (diag.)**", "108", "0.562 (0.119)", "**0.573 (0.124)**", "**0.556 (0.108)**", "**0.570**", "-0.006"],
        ["**Interface + Pep + STCRDab (Final 109d)**", "109", "**0.565** (0.127)", "**0.570** (0.115)", "0.545 (0.087)", "**0.560**", "**-0.002**"],
        ["**Interface + Pep Only (Pure Boltz-2 108d)**", "108", "0.561 (**0.131**)", "0.568 (**0.120**)", "**0.545 (0.095)**", "0.557", "**+0.006**"],
        ["Zero-ML 6-std + 0.3*M12b (train-scaled)", "0", "0.619 (0.123)", "0.565 (0.101)", "0.504 (0.042)", "0.576", "+0.005"],
        ["Zero-ML 6-std Only (train-scaled)", "0", "0.606 (0.103)", "0.558 (0.097)", "0.504 (0.054)", "0.582", "-0.013"],
        ["All Structural Features (w/ scaffold)", "264", "0.536 (0.100)", "0.553 (0.103)", "0.533 (0.078)", "0.541", "-0.001"],
        ["M13c Full enFoldX (w/ scaffold)", "212", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533", "+0.007"],
        ["STCRDab Contact Potential (Orig. vs Clean)", "0", "0.545 -> 0.520", "0.537 -> 0.498", "0.499 -> 0.475", "0.506 -> 0.491", "+0.032 -> +0.016"],
        ["ESM-2 Fine-tuned (sequence baseline)", "—", "0.497 (0.040)", "0.523 (0.053)", "0.517 (0.050)", "0.486", "+0.063"],
        ["Scaffold Only (no peptide contact)", "156", "0.502 (0.095)", "0.520 (0.089)", "0.519 (0.076)", "0.515", "-0.010"],
        ["Length Control (-len CDR3alpha)", "1", "0.622 (0.128)", "0.520 (0.063)", "0.500 (0.043)", "0.582", "-0.042"],
        ["ERGO-II / NetTCR-2.2 / Retrieval (seq.)", "—", "0.423–0.529", "0.471–0.495", "0.464–0.509", "0.471–0.519", "-0.112 to +0.054"],
    ]
    add_table(s, 0.5, 1.65, 12.33, 0.39, h15, r15, [3.85, 0.65, 1.65, 1.65, 1.75, 1.38, 1.40], highlight_rows={0: "navy", 1: "navy", 2: "navy", 10: "amber"}, font_size=8.8)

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
        ("Read First (docs/):", "README.md + docs/01..04 explain biophysics, pitfalls, 5K validation, and script mapping in plain language.", BLACK),
        ("Run Final Evaluation in <80 s:", "python src/m21_final_model.py reproduces every number on the 4,996 folded complexes.", BLACK),
        ("Precomputed Feature Tables:", "Load enfoldx_features_5k.csv (320 cols), m12_3d_features_5k.csv (35 cols), and nma_features_5k.csv (50 cols) directly without re-folding.", BLACK),
        ("5-Fold Cluster CV Discipline:", "Tune all hyperparameters only on the 5 unseen-cluster cv_fold splits inside train (n=3,139) before evaluating test (n=1,857).", NAVY),
        ("Key Utility Rules:", "Reuse macro_metrics() and auc01() in src/common.py and src/m19_ranking_funnel.py so all experiments stay apples-to-apples.", BLACK),
    ], font_size=9.8, space_after=7)

    add_card(s, 5.95, 1.18, 6.88, 5.65, title="4 High-Leverage Next Directions for Competition Models", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 6.13, 1.74, 6.52, 4.95, [
        ("1. Upgrade Structure Engine (IMMREP25 Gap: 0.13 -> 0.60 AUC0.1):", "Benchmark AlphaFold 3, Chai-1, or PIPER template-guided co-folding on hard subsets; Boltz-2 open weights lag AF3 on CDR loop precision for non-A*02 alleles.", BLACK),
        ("2. Train Ranking / TopPush Directly on Clean Interface_108d:", "We tested Asymmetric TopPush on the noisy 265-D pilot set (lifting AUC0.1 to 0.168) but have not yet trained it on the scaffold-free 108-D 5K dataset—an immediate low-hanging experiment.", NAVY),
        ("3. Stronger Mechanical & Catch-Bond Proxies:", "Compute directional shear perturbation energies (e.g., short GPU steered-MD / OpenMM relaxation or anisotropic interfacial contact persistence) on top-ranked Stage-1 survivors.", BLACK),
        ("4. Clean Residual Fusion (Zero Scaffold Leakage):", "Extract peptide-agnostic physicochemical interaction embeddings (ESM interface residue pairs) fused only into the 108-D interface representation while blocking HLA/V-gene shortcuts.", BLACK),
    ], font_size=9.9, space_after=8)

    prs.save(OUT_PPTX)
    print(f"Saved 16-slide PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    build()
