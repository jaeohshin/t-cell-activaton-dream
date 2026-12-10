"""
Generate a 16-slide Korean kickoff presentation (.pptx, 16:9, pure white
background, black ink + 2 accent colors, directly importable into Google Slides)
for teammates joining the CASP-DREAM TAP Challenge.

Run with:
  /home/jaeohshin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
      /data/work/dream/src/build_kickoff_slides_kr.py
"""
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = "/data/work/dream"
OUT_PPTX = f"{ROOT}/results/CASP_DREAM_TAP_Kickoff_Slides_KR.pptx"
PYMOL = f"{ROOT}/results/pymol"
FIGS = f"{ROOT}/results/figs/slides"

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

NAVY = RGBColor(0x1D, 0x4E, 0xD8)
NAVY_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_SOFT = RGBColor(0xFF, 0xF7, 0xED)

FONT_MAIN = "Noto Sans CJK KR"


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

    tb_sec = slide.shapes.add_textbox(Inches(0.5), Inches(0.20), Inches(11.5), Inches(0.24))
    tf = tb_sec.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = section
    p.font.name = FONT_MAIN
    p.font.size = Pt(9.0)
    p.font.bold = True
    p.font.color.rgb = NAVY

    tb_tit = slide.shapes.add_textbox(Inches(0.5), Inches(0.44), Inches(12.33), Inches(0.52))
    tf = tb_tit.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(17.8)
    p.font.bold = True
    p.font.color.rgb = BLACK

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.02), Inches(12.33), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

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
        pc.font.size = Pt(7.6)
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


def add_card(slide, left, top, width, height, title=None, accent=None, bg_color=LIGHT_BG, border_color=BORDER, two_line_title=False):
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
        tb_t = slide.shapes.add_textbox(Inches(left + 0.16), Inches(y_text), Inches(width - 0.32), Inches(0.50 if two_line_title else 0.34))
        tf = tb_t.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_MAIN
        p.font.size = Pt(11.3)
        p.font.bold = True
        p.font.color.rgb = accent if accent is not None else BLACK
        y_text += (0.54 if two_line_title else 0.38)
    return y_text


def add_sentences(slide, left, top, width, height, items, font_size=9.9, space_after=6.0):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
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


def add_table(slide, left, top, width, row_h, headers, rows, col_widths, highlight_rows=None, font_size=9.0):
    highlight_rows = highlight_rows or {}
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_h * n_rows))
    tbl = shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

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
            txt = str(val)
            is_bold = hl is not None and (ci == 0 or "**" in txt)
            p.text = txt.replace("**", "")
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.bold = is_bold
            p.font.color.rgb = NAVY if (hl == "navy" and ci in (0, 2, 3)) else BLACK
    return shape


def build():
    prs = new_deck()

    # =========================================================================
    # SLIDE 1: 표지 및 연구 개요
    # =========================================================================
    s = add_blank_slide(
        prs,
        "CASP-DREAM TAP 챌린지 · 팀 킥오프 브리핑",
        "미지 항원 펩타이드에 대한 T세포 활성화 예측: 사전 연구 요약 및 출발점",
        1,
        citation="벤치마크 기준: VDJdb (2026-11-06) 기반 편집거리 >=5 엄격 분할. 선행 실험 28회 및 Boltz-2 4자 복합체 5,000개(25,000개 3D 구조) 검증 포함.",
    )
    add_card(s, 0.5, 1.24, 12.33, 1.42, accent=NAVY, bg_color=NAVY_SOFT, border_color=NAVY)
    add_sentences(s, 0.72, 1.44, 11.9, 1.10, [
        ("이 발표 자료의 목적:", "T세포–항원 예측 분야를 처음 접하는 동료 연구원에게 지금까지 검증한 생물학적 배경, 실패 함정, 그리고 바로 모델 개발을 시작할 수 있는 5,000개 구조 데이터와 베이스라인 코드를 공유합니다.", NAVY),
        ("핵심 결론 한눈에 보기:", "아미노산 서열만 보는 기존 모델은 처음 보는 항원에서 무작위(0.50)로 무너지는 반면, 4자 복합체 5-시드 구조 앙상블에서 배경(스캐폴드) 피처를 제거하고 접촉·강성 물리를 결합하면 일관된 일반화 성능을 얻습니다.", BLACK),
    ], font_size=10.5, space_after=8)

    c_w = 3.92
    yt = add_card(s, 0.5, 2.86, c_w, 3.88, title="1. 대회가 요구하는 과제", accent=NAVY)
    add_sentences(s, 0.68, yt + 0.04, c_w - 0.36, 3.15, [
        ("4가지 입력 서열:", "모델은 T세포 수용체 사슬(CDR3α, CDR3β), 항원 펩타이드(peptide), 항원 제시 분자(HLA) 서열을 받아 활성화 확률을 출력합니다.", BLACK),
        ("엄격한 미지 항원 조건:", "테스트 펩타이드는 학습 펩타이드와 Levenshtein 편집거리가 4 이상 떨어져야 하며, 우리 벤치마크는 전원 5 이상으로 분리했습니다.", BLACK),
        ("조기 농축 지표 (AUC₀.₁):", "실험 검증할 상위 10% 안에 실제 양성 TCR을 얼마나 촘촘히 올리는지가 핵심이며, 동일 HLA 오답 구별력이 필수입니다.", BLACK),
    ], font_size=9.8, space_after=7)

    yt = add_card(s, 4.7, 2.86, c_w, 3.88, title="2. 지금까지 검증한 범위", accent=AMBER)
    add_sentences(s, 4.88, yt + 0.04, c_w - 0.36, 3.15, [
        ("28회 서열·단독 구조 실험:", "결정트리, ESM-2 언어모델, CNN, 대조학습, 최근접 검색, NetTCR-2.2, ERGO-II 및 pMHC 단독 구조까지 전부 미지 항원에서 실패했습니다.", BLACK),
        ("5,000개 4자 구조 앙상블:", "계층화 샘플링한 5,000개 4자 복합체를 Boltz-2 5-시드로 폴딩하여 신뢰도·3D 접촉 에너지·용수철 진동 강성(NMA)을 추출했습니다.", BLACK),
        ("정직한 교란변수 감사:", "14-펩타이드 평균에 숨어 있던 CDR3α 길이 편중과 결정구조 DB 중복을 사후 감사로 밝혀 착시를 배제했습니다.", AMBER),
    ], font_size=9.8, space_after=7)

    yt = add_card(s, 8.9, 2.86, c_w, 3.88, title="3. 동료가 바로 쓸 수 있는 자산", accent=NAVY)
    add_sentences(s, 9.08, yt + 0.04, c_w - 0.36, 3.15, [
        ("사전 추출된 5,000개 피처:", "유효 복합체 4,996개의 enFoldX 앙상블(320열), 3D 접촉 에너지(35열), NMA 동역학(50열) 표가 CSV로 준비되어 있습니다.", BLACK),
        ("표준 평가 하네스:", "펩타이드별 macro AUROC, 동점 안전 AUC₀.₁, 동일·타 HLA 분리, 8-클러스터 및 완전 미지 6종 평가를 스크립트 1개로 재현합니다.", BLACK),
        ("열려 있는 개선 기회:", "상위 구조 예측기 교체, 계면 피처 기반 랭킹 손실 학습, 물리적 전단력 프록시 고도화 등 후속 과제가 명확합니다.", BLACK),
    ], font_size=9.8, space_after=7)

    # =========================================================================
    # SLIDE 2: 핵심 발견 #1 (앞장 요약)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 1 · 핵심 발견 먼저 보기 (1 / 2)",
        "서열 모델은 항원을 외울 뿐이지만, 3D 계면 앙상블은 미지 항원 벽을 넘습니다",
        2,
        citation="동일 테스트셋(n=1,857, 편집거리 >=5 미지 펩타이드 14종, 독립 클러스터 8개, STCRDab·학습셋 모두 미지인 비-A*02 펩타이드 6종) 기준 비교.",
    )
    add_sentences(s, 0.5, 1.14, 12.33, 0.54, [
        ("핵심 요약:", "엄격히 분리된 미지 항원과 동일 HLA 내 어려운 오답(within-HLA)을 대상으로 평가하면, 기존 서열 SOTA는 무작위(0.47–0.52)에 머무르나 스캐폴드 제거 4자 구조 계면 모델은 모든 축에서 일관되게 앞섭니다.", NAVY),
    ], font_size=10.2, space_after=4)

    headers = ["모델 / 접근 방식", "14-펩타이드\nAUROC (AUC₀.₁)", "8-클러스터\nAUROC (AUC₀.₁)", "완전 미지 6종\nAUROC (AUC₀.₁)", "동일 HLA 구별\n(within-HLA)"]
    rows = [
        ["무작위 추측 기준선 (동전 던지기)", "0.500 (0.050)", "0.500 (0.050)", "0.500 (0.050)", "0.500"],
        ["NetTCR-2.2 (공식 코드 정직 재학습 CNN)", "0.529 (0.061)", "0.471 (0.048)", "0.464 (0.039)", "0.506"],
        ["ERGO-II (공식 코드 정직 재학습 AE+LSTM)", "0.504 (0.063)", "0.495 (0.055)", "0.467 (0.048)", "0.471"],
        ["ESM-2 미세조정 (단백질 언어모델 35M)", "0.497 (0.040)", "0.523 (0.053)", "0.517 (0.050)", "0.486"],
        ["STCRDab 접촉 포텐셜 단독 (220 결정구조, 무학습)", "0.545 (0.069)", "0.537 (0.064)", "0.499 (0.040)", "0.506"],
        ["전체 Boltz-2 앙상블 (스캐폴드 포함 212피처)", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533"],
        ["**순수 계면 앙상블 108d (Boltz-2 + NMA + 3D)**", "**0.561 (0.131)**", "**0.568 (0.120)**", "**0.545 (0.095)**", "**0.557**"],
        ["**계면 앙상블 + 접촉표 109d (최종 권장 모델)**", "**0.565 (0.127)**", "**0.570 (0.115)**", "**0.545 (0.087)**", "**0.560**"],
    ]
    add_table(s, 0.5, 1.74, 12.33, 0.42, headers, rows, [4.73, 1.9, 1.9, 1.9, 1.9], highlight_rows={6: "navy", 7: "navy"}, font_size=9.2)

    yt = add_card(s, 0.5, 5.74, 5.95, 1.12, title="왜 상위 10% 조기 농축도(AUC₀.₁)가 중요한가", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 0.68, yt, 5.60, 0.62, [
        "실제 실험실에서는 예측 점수 최상위 소수 후보만 검증합니다. AUC₀.₁을 서열 모델(0.048–0.055)에서 0.120–0.131로 높이면 상위 10% 안의 실제 활성화 쌍 밀도가 두 배 이상 늘어납니다.",
    ], font_size=9.4)

    yt = add_card(s, 6.68, 5.74, 6.15, 1.12, title="왜 8-클러스터와 완전 미지 6종을 따로 재는가", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 6.86, yt, 5.80, 0.62, [
        "테스트 14종 중 절반이 NLVPMVATV 단일 변이체입니다. 클러스터 균등 평균과 비-A*02 미지 6종까지 함께 통과해야 특정 항원 편중에 기대지 않은 진짜 일반화로 인정할 수 있습니다.",
    ], font_size=9.4)

    # =========================================================================
    # SLIDE 3: 핵심 발견 #2 (앞장 요약)
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 1 · 핵심 발견 먼저 보기 (2 / 2)",
        "5,000개 복합체 검증에서 밝혀낸 세 가지 설계 원칙",
        3,
        citation="스캐폴드 제거 및 교란변수 회귀 검정 결과는 results/M21_final_summary.csv 및 results/M21_audit_checks.json에 저장되어 있습니다.",
    )
    add_sentences(s, 0.5, 1.14, 12.33, 0.48, [
        ("세부 내용을 보기 전 핵심 정리:", "새로운 펩타이드로 일반화되는 모델과 학습 데이터 지름길에 빠지는 모델을 가르는 세 가지 구조적 원칙을 확인했습니다.", BLACK),
    ], font_size=10.2, space_after=4)

    cards = [
        ("원칙 1 · 반드시 4자 전체를 5-시드로 접는다", NAVY, True, [
            ("pMHC 단독 구조 절대 금지:", "TCR 없이 pMHC 단독 구조의 기하 피처 94개를 넣으면 연속 실수값이 펩타이드 해시 지문으로 악용되어 within-HLA AUROC가 0.326–0.371까지 추락합니다.", BLACK),
            ("5-시드 구조 일관성 포착:", "한 복합체를 5개 난수 시드로 반복 예측하면, 양성 쌍은 CDR3 루프가 같은 자리에 모이고 오답은 시드마다 흩어지는 차이를 잴 수 있습니다.", BLACK),
            ("기계적 강성화(NMA) 결합:", "결합 전후 스프링 네트워크 진동 변화를 계산해, 접촉면이 맞물려 뻣뻣하게 잠기는 정도를 측정합니다.", BLACK),
        ]),
        ("원칙 2 · TCR·HLA 배경(스캐폴드) 156개를 지운다", NAVY, True, [
            ("전체 피처는 학습셋에 과적합:", "전체 264개 피처 중 156개는 V-유전자와 HLA 자체 신뢰도여서 학습 교차검증(0.695)만 부풀리고 테스트(0.536)에서는 오히려 방해가 됩니다.", BLACK),
            ("배경만 쓰면 미지 항원 0.502:", "펩타이드 접촉 없이 그 156개 배경 피처만으로 학습하면 CV는 0.700이 나오지만 테스트에서는 0.502로 완전히 무너집니다.", BLACK),
            ("계면 108피처만 남기면 반등:", "배경을 지우자 CV는 0.666으로 내려간 반면 테스트 8-클러스터(0.570)와 within-HLA(0.560)가 모두 상승했습니다.", BLACK),
        ]),
        ("원칙 3 · 루프 길이 및 클러스터 교란변수를 경계한다", AMBER, True, [
            ("-CDR3α 길이 착시 주의:", "테스트 7종이 속한 NLV 변이체군은 공공 TCR의 CDR3α 길이가 짧아, 구조 없이 단순히 짧은 루프만 뽑아도 14-펩타이드 평균이 0.622가 됩니다.", BLACK),
            ("8-클러스터·완전 미지 6종 필수:", "이 길이 편법은 8-클러스터 0.520, 완전 미지 6종 0.500으로 즉시 붕괴하며, 무학습 6-표준편차 점수도 절반가량이 길이 효과였습니다.", BLACK),
            ("계면 108피처는 통제 후에도 생존:", "펩타이드, V-유전자, CDR3 길이를 모두 회귀 통제한 within-HLA 로지스틱 회귀에서도 +0.389의 유의한 양의 계수를 유지합니다.", BLACK),
        ]),
    ]
    for i, (ctitle, acc, two_l, bullets) in enumerate(cards):
        x = 0.5 + i * 4.21
        yt = add_card(s, x, 1.72, 3.91, 5.10, title=ctitle, accent=acc, two_line_title=two_l)
        add_sentences(s, x + 0.16, yt, 3.59, 6.68 - yt, bullets, font_size=9.5, space_after=7)

    # =========================================================================
    # SLIDE 4: 생물학적 배경 I — 4자 복합체 구조
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 2 · 생물학적 배경 (1 / 3)",
        "4개의 입력 서열은 3차원에서 어떻게 맞물리는가? TCR–pMHC 면역 시냅스",
        4,
        citation="구조적 개요 참고: Mechanotransduction through T cell receptors, Exp Mol Med (2026), DOI: 10.1038/s12276-026-01639-w.",
    )
    add_card(s, 0.5, 1.18, 6.15, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/slide_cartoon_anatomy.jpg", 0.62, 1.30, 5.91, 5.40)

    yt = add_card(s, 6.88, 1.18, 5.95, 5.65, title="3차원 공간에서 각 서열이 맡는 역할", accent=NAVY)
    add_sentences(s, 7.06, yt + 0.02, 5.60, 4.85, [
        ("항원 펩타이드 (Peptide, 8–11 아미노산):", "바이러스나 암세포 내부 단백질이 잘려 만들어지는 짧은 조각으로, 항원제시세포(APC) 표면에 올라가 T세포의 판별 대상이 됩니다.", BLACK),
        ("HLA / MHC Class I 결합 홈:", "펩타이드를 품어 T세포에 보여주는 접시 단백질입니다. 데이터셋의 HLA 유사서열(pseudosequence)은 이 홈 안쪽 아미노산들을 추린 것입니다.", BLACK),
        ("T세포 수용체 (TCRα · TCRβ):", "두 사슬이 짝을 이루며, 생식선 V/J 유전자 뼈대 끝에 서열 다양성이 극대화된 CDR3α·CDR3β 루프가 매달려 있습니다.", BLACK),
        ("왜 CDR3 루프 접촉이 핵심인가:", "TCR은 pMHC 위로 대각선 방향으로 내려앉아, CDR1/2 뼈대는 주로 HLA 나선에 걸치고 가운데 CDR3α/β 끝부분이 펩타이드를 직접 읽습니다.", NAVY),
        ("전장 V-도메인 복원이 필요한 이유:", "공개 데이터는 보통 짧은 CDR3 문자열만 주므로, 우리는 thimble 도구로 V/J 뼈대까지 포함한 완전한 가변 도메인을 복원해 폴딩했습니다.", BLACK),
    ], font_size=9.7, space_after=7)

    # =========================================================================
    # SLIDE 5: 생물학적 배경 II — 캐치 본드 & 기계적 활성화
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 2 · 생물학적 배경 (2 / 3)",
        "왜 정적 결합력(Kd)만으로는 부족한가? T세포 활성화는 기계적 현상입니다",
        5,
        citation="Liu et al., Cell (2014) DOI: 10.1016/j.cell.2014.02.053; Sibener et al., Cell (2018); McKeithan, PNAS (1995); Notti et al., Nat Commun (2025) DOI: 10.1038/s41467-025-66939-7.",
    )
    yt_l = add_card(s, 0.5, 1.18, 6.65, 5.65, title="수평 전단력 하의 슬립 본드 vs. 캐치 본드 모식도", accent=NAVY, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/slide_cartoon_catchbond.jpg", 0.62, yt_l, 6.41, 4.45)
    add_sentences(s, 0.68, 6.18, 6.30, 0.56, [
        "왼쪽(오답): 당기면 곧바로 미끄러져 떨어집니다(Slip bond). 오른쪽(정답): ~10 pN 전단력 아래 계면이 잠겨 결합 수명이 길어지고 큰 CD45 효소가 밀려납니다.",
    ], font_size=9.0)

    yt = add_card(s, 7.38, 1.18, 5.45, 5.65, title="우리 모델의 피처 설계를 이끈 4가지 원리", accent=AMBER)
    add_sentences(s, 7.55, yt + 0.02, 5.10, 4.90, [
        ("단순 결합 != T세포 활성화:", "가만히 있을 때 강하게 붙더라도 신호가 켜지지 않는 비활성 고친화도 쌍이 흔하며, 단일 분자 힘 측정에서 진짜 항원만 반응합니다.", BLACK),
        ("전단력 아래 버티는 캐치 본드:", "T세포가 세포골격으로 옆으로 잡아당길 때 펩타이드가 물리적 걸쇠로 작동해 결합이 오히려 단단히 잠기면 활성화가 일어납니다.", AMBER),
        ("시간차 검증과 CD45 배제:", "신호 전달 효소들이 모이려면 약 14 nm 좁은 틈을 수 초 이상 유지해, 크기가 ~50 nm인 억제성 인산효소 CD45를 바깥으로 밀어내야 합니다.", BLACK),
        ("닫힘 -> 열림 구조 전이 (2025 Cryo-EM):", "항원 결합 시 수용체 전체가 길게 펴지는 구조 전이가 필수이므로, 정적 스냅샷 1장보다 앙상블 변화와 강성 차이가 더 많은 정보를 담습니다.", BLACK),
        ("공개 데이터의 구조적 한계:", "VDJdb 등 공개 DB는 힘 측정이 아닌 결합·특이성 위주 라벨을 담고 있어, 서열만으로는 근본적인 예측 상한이 낮습니다.", NAVY),
    ], font_size=9.5, space_after=6.5)

    # =========================================================================
    # SLIDE 6: 벤치마크 설계와 4대 평가 함정
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 2 · 벤치마크 및 평가 규율",
        "엄격한 미지 항원 분할과 발표 성능을 부풀리는 4가지 함정",
        6,
        citation="평가 규율은 미지 펩타이드 국제 벤치마크 IMMREP25 (Richardson, Bradley, Meysman, Nielsen et al., bioRxiv 2026, DOI: 10.64898/2026.03.30.715276)에 맞추어 설계했습니다.",
    )
    yt = add_card(s, 0.5, 1.18, 5.85, 2.75, title="VDJdb 2026-11-06 기반 분할 및 5K 코호트", accent=NAVY)
    add_sentences(s, 0.68, yt, 5.50, 2.10, [
        ("항원 중복 완벽 차단:", "총 577,795쌍(학습 183종 vs 테스트 14종 펩타이드)을 단일 연결 클러스터링하여 모든 테스트 펩타이드가 학습셋과 편집거리 5 이상 떨어지게 했습니다.", BLACK),
        ("5,000개 정밀 검증셋 (유효 4,996개):", "테스트 1,857개는 양성 대 동일 HLA 오답 1:2 비율 위주(모니터링용 타 HLA 포함)로 짜고, 학습 3,139개는 90개 클러스터 기반 5-fold CV로 나눴습니다.", BLACK),
    ], font_size=9.6, space_after=7)

    yt = add_card(s, 0.5, 4.10, 5.85, 2.73, title="오답의 두 얼굴: within-HLA vs. across-HLA", accent=AMBER)
    add_sentences(s, 0.68, yt, 5.50, 2.10, [
        ("어려운 오답 (within-HLA):", "같은 HLA 접시에 올라가는 다른 펩타이드용 TCR을 섞어 만든 오답입니다. V-유전자와 HLA 궁합이 이미 맞으므로 순수 펩타이드 인식력만 평가합니다.", BLACK),
        ("쉬운 오답 (across-HLA):", "예를 들어 HLA-B*08 출신 TCR을 HLA-A*02 펩타이드와 짝지은 오답입니다. 펩타이드를 전혀 몰라도 MHC 종류만 보고 맞힐 수 있습니다.", BLACK),
        ("HLA 편향 격차 (Shortcut Gap):", "across AUROC 빼기 within AUROC로 정의하며, 지름길이 없는 공정한 모델은 이 값이 0에 가깝습니다.", AMBER),
    ], font_size=9.6, space_after=6)

    yt = add_card(s, 6.58, 1.18, 6.25, 5.65, title="동료들이 반드시 지켜야 할 4가지 평가 규율", accent=NAVY)
    add_sentences(s, 6.76, yt + 0.02, 5.90, 4.95, [
        ("1. 전체 통합(Pooled) AUROC 사용 금지:", "서로 다른 펩타이드를 한 바구니에 섞어 채점하면 양성 비율이 높은 쉬운 항원을 위로 올리는 것만으로 0.70이 넘습니다. 반드시 펩타이드별 macro AUROC와 macro AUC₀.₁을 씁니다.", BLACK),
        ("2. within-HLA와 across-HLA 분리 보고:", "타 HLA 구별은 0.70인데 동일 HLA 구별이 0.48이라면, 실제 환자 HLA에 올라온 후보를 가려내는 데 아무 쓸모가 없습니다.", BLACK),
        ("3. 테스트 시점 후처리 정규화 절대 금지:", "테스트 배치 안에서 TCR별 또는 펩타이드별 Z-score·순위화를 수행하면 분포 누수가 발생합니다. 모든 스케일러는 학습셋에서만 적합해야 합니다.", AMBER),
        ("4. 공개 사전학습 가중치의 편집거리 감사 필수:", "배포된 NetTCR-2.2(0.756), ERGO-II(0.753), TULIP(0.633) 가중치가 높아 보인 이유는 테스트 14종 중 13종이 저자 학습셋과 편집거리 0~1이었기 때문이며, 유일한 7편집거리 항원 LTDEMIAQY에서는 무너졌습니다.", AMBER),
    ], font_size=9.5, space_after=8)

    # =========================================================================
    # SLIDE 7: 베이스라인 실패 감사
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · 선행 베이스라인 실패 감사",
        "28회 선행 실험: 서열 모델의 일괄 붕괴와 pMHC 단독 구조 해싱 함정",
        7,
        citation="공식 코드 재학습 비교: NetTCR-2.2 (Jensen & Nielsen, eLife 2024, DOI: 10.7554/eLife.93934); ERGO-II (Springer et al., Front Immunol 2021, DOI: 10.3389/fimmu.2021.664514).",
    )
    add_sentences(s, 0.5, 1.14, 12.33, 0.46, [
        ("왜 서열 전용 모델과 pMHC 단독 구조를 배제했는가?", "대표적인 서열 신경망과 언어모델, 심지어 TCR 없는 pMHC 3D 피처까지 모두 학습한 펩타이드(Seen)에서는 0.93~0.99를 기록했으나 미지 펩타이드에서 일제히 무너졌습니다.", BLACK),
    ], font_size=9.9)

    headers7 = ["선행 모델 (전체 벤치마크, 14종 미지 펩타이드)", "학습 펩타이드\nAUROC", "미지 항원\nMacro AUROC", "미지 항원\nwithin-HLA", "실패 메커니즘 요약"]
    rows7 = [
        ["M1 · 펩타이드+HLA만 입력 (TCR 제거 대조군)", "0.504", "0.500", "0.508", "순수 펩타이드·HLA 빈도 지름길 기준선"],
        ["M2 · k-mer + Atchley LightGBM (864피처)", "0.952", "0.563", "0.421", "HLA 편향(+0.155)만 학습하고 동일 HLA 실패"],
        ["M3/M4 · ESM-2 동결 및 미세조정 (650M/35M)", "0.937–0.939", "0.498–0.504", "0.348–0.399", "고차원 언어모델 임베딩이 학습 펩타이드를 암기"],
        ["M5b · TULIP 트랜스포머 (우리 분할 정직 재학습)", "0.613", "0.505", "0.501", "배포 가중치(0.633)는 VDJdb 중복 누수였음을 입증"],
        ["M8/M10 · 상호작용 CNN 및 NetTCR형 CNN", "0.935–0.937", "0.527–0.533", "0.390–0.391", "짧은 모티프 필터가 편집거리 4 이상에서 전이 불가"],
        ["M14 · NetTCR-2.2 (저자 공식 코드 정직 재학습)", "0.995 (val)", "0.527", "0.459", "AUC₀.₁ = 0.046 (무작위 0.050보다 낮음)"],
        ["M16 · ERGO-II (저자 공식 코드 정직 재학습)", "0.994 (val)", "0.495", "0.428", "AUC₀.₁ = 0.041 (새로운 항원에 전이 불가)"],
        ["**M11b · pMHC 단독 Boltz-2 구조 (TCR 제외)**", "**0.952**", "**0.500**", "**0.326**", "**연속 3D 수치가 펩타이드 지문 해시로 악용됨**"],
    ]
    add_table(s, 0.5, 1.66, 12.33, 0.43, headers7, rows7, [4.20, 1.35, 1.45, 1.45, 3.88], highlight_rows={7: "amber"}, font_size=8.9)

    yt = add_card(s, 0.5, 5.70, 12.33, 1.16, title="동료를 위한 핵심 경고: TCR을 뺀 채 pMHC 단독 3D 구조를 쓰지 마세요", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 0.70, yt, 11.9, 0.65, [
        "pMHC 단독 구조에서 94개 연속 기하 수치(SASA, bulge 등)를 뽑아 트리에 넣자, 모델이 각 학습 펩타이드의 고유 지문을 외우는 해시 테이블로 악용하면서 within-HLA AUROC가 0.326–0.371까지 급락했습니다. 반드시 4자 복합체 전체로만 모델링해야 합니다.",
    ], font_size=9.7)

    # =========================================================================
    # SLIDE 8: 전체 5,000개 파이프라인 흐름도
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · 전체 모델링 아키텍처",
        "4자 복합체 Boltz-2 파이프라인 전체 흐름 (5,000개 × 5 확산 시드)",
        8,
        citation="3D 구조 예측 엔진: Boltz-2 (Passaro S, Corso G, Wohlwend J, Barzilay R, Jaakkola T et al., bioRxiv 2025, DOI: 10.1101/2025.06.14.659707).",
    )
    add_sentences(s, 0.5, 1.14, 12.33, 0.46, [
        ("파이프라인 설계 철학:", "서열 문자열에서 곧바로 활성화 확률을 회귀하는 대신, 4자 복합체를 5개 3D 구조 앙상블로 펼친 뒤 세 가지 물리 계면 신호만 추출해 가볍게 보정합니다.", BLACK),
    ], font_size=9.9)

    stages = [
        ("1단계 · 4자 입력 조립", NAVY, [
            ("전장 V-도메인 복원:", "thimble로 V/J 유전자와 CDR3를 결합해 완전한 TCRα·TCRβ 가변 도메인 서열을 만듭니다.", BLACK),
            ("서열 MSA 누수 차단:", "HLA 결합 홈(Chain M)에만 오프라인 .a3m MSA를 넣고, TCR(A·B)과 펩타이드(P)는 msa: empty로 둡니다.", BLACK),
            ("위유전자 정지코돈 필터:", "TRBV21-1*01 정지코돈(*) 4건을 잔기 수 검증이 자동 제외해 4,996개만 통과합니다.", BLACK),
        ]),
        ("2단계 · Boltz-2 5-시드 폴딩", NAVY, [
            ("표준 정밀도 실행:", "recycling=3, sampling_steps=200, diffusion_samples=5 설정으로 복합체당 약 21초에 폴딩했습니다.", BLACK),
            ("25,000개 3D 구조 확보:", "학습 3,142개와 테스트 1,858개를 다중 GPU 클러스터와 로컬 RTX 4090으로 전부 예측했습니다.", BLACK),
            ("경량화 속도 벤치마크:", "r=2, s=100 (11.9초) 조건에서도 앙상블 평균 상관계수 0.93–0.98을 확인했습니다.", BLACK),
        ]),
        ("3단계 · 3종 물리 피처 추출", AMBER, [
            ("1. enFoldX 계면 신뢰도:", "pLDDT, PAE, ipTM 및 연성 접촉 확률(8 Å 시그모이드)의 5-시드 평균·표준편차를 계산합니다.", BLACK),
            ("2. STCRDab 3D 접촉 에너지:", "예측 3D 좌표에서 실제 5.0 Å 이내로 맞닿은 CDR3–펩타이드 잔기쌍에만 아미노산 궁합표를 적용합니다.", BLACK),
            ("3. NMA 용수철 강성화:", "결합 전후 Cα ANM 행렬(Rc=15 Å)을 풀어 계면 요동 감소량(ΔMSF)과 전단/수직 비를 구합니다.", BLACK),
        ]),
        ("4단계 · 스캐폴드 제거 및 보정", NAVY, [
            ("배경 피처 156개 삭제:", "A·B·M 단독 신뢰도, TCR–HLA 접촉, 단백질 크기에 비례하는 전역 고유값(λ₁~₅)을 버립니다.", BLACK),
            ("순수 계면 108피처 유지:", "TCR–펩타이드 직접 접촉·3D 에너지·NMA 강성화·펩타이드 pLDDT/ipTM만 남깁니다.", BLACK),
            ("얕은 앙상블 보정:", "학습셋 기준 표준화 후 Ridge + LightGBM + RandomForest를 균등 평균해 과적합을 막습니다.", BLACK),
        ]),
    ]
    for i, (st, acc, items) in enumerate(stages):
        x = 0.5 + i * 3.13
        yt = add_card(s, x, 1.74, 2.94, 5.02, title=st, accent=acc)
        add_sentences(s, x + 0.14, yt, 2.66, 4.30, items, font_size=9.2, space_after=7)

    # =========================================================================
    # SLIDE 9: 아이디어 ① STCRDab 접촉 포텐셜
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · 아이디어별 도입 이유와 결과 (1 / 4)",
        "아이디어 1: 무학습 실험 결정구조 접촉 포텐셜 (서열 사전점수 & 3D 접촉)",
        9,
        citation="아이디어 출처 (TCRen): Karnaukhov VK, Shugay M et al., Nat Comput Sci 4:510–521 (2024) DOI: 10.1038/s43588-024-00653-0.",
    )
    yt = add_card(s, 0.5, 1.18, 6.95, 2.65, title="왜 이 아이디어를 넣었을까?", accent=NAVY)
    add_sentences(s, 0.68, yt, 6.60, 1.98, [
        ("핵심 가설:", "활성화 라벨에 학습 파라미터가 개입하면 에피토프 암기가 생기므로, 실제 TCR–pMHC 결정구조 220개(STCRDab)에서 물리적 아미노산 접촉 궁합만 추출하면 미지 펩타이드에도 전이될 것이라 기대했습니다.", BLACK),
        ("구현 원리:", "5.0 Å 이내 중원자 접촉 3,423건으로 20×20 log-odds 에너지표 e(a,b) = -log[f(a,b)/(f(a)f(b))]와 사슬별(α/β) 상대 위치 지도를 만들었습니다(학습 파라미터 0개).", BLACK),
    ], font_size=9.6, space_after=7)

    yt = add_card(s, 0.5, 4.00, 6.95, 2.85, title="서열 합성곱에서 3D 앙상블 결합으로 — 그리고 솔직한 한계", accent=AMBER)
    add_sentences(s, 0.68, yt, 6.60, 2.20, [
        ("서열 점수 vs 3D 접촉 에너지:", "서열 버전(M12b)은 평균 위치 지도로 점수를 추정하지만, 3D 버전은 Boltz-2가 예측한 5개 구조 각각에서 실제 5.0 Å 이내로 맞닿은 잔기쌍의 에너지 합과 표준편차를 뽑습니다.", BLACK),
        ("확인된 성과:", "서열 접촉점수 단독으로도 14-펩타이드 기준 0.545를 얻었고, 3D 계면 피처들과 결합 시 상호보완적 성능을 보였습니다.", BLACK),
        ("감사에서 찾은 주의점:", "STCRDab 안에 테스트 펩타이드인 GILGFVFTL·NLVPMVATV 결정구조가 들어 있어, 유사 항원(편집거리 <4, 14개)을 빼고 재계산하면 단독 성능이 0.545→0.520(8-클러스터 0.498)으로 낮아집니다.", AMBER),
    ], font_size=9.4, space_after=6)

    yt = add_card(s, 7.68, 1.18, 5.15, 5.67, title="양성 복합체 C00028의 예측 3D 접촉 (<5.0 Å)", accent=NAVY, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/03_interface_contacts_C00028.png", 7.82, yt, 4.87, 4.35)
    add_sentences(s, 7.85, 6.24, 4.82, 0.54, [
        "주황색: CDR3 루프, 보라/빨강 스틱: 펩타이드, 노란 점선: STCRDab 에너지가 부과되는 5.0 Å 이내 직접 접촉쌍.",
    ], font_size=8.9)

    # =========================================================================
    # SLIDE 10: 아이디어 ② Boltz-2 4자 복합체 5-시드 앙상블
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · 아이디어별 도입 이유와 결과 (2 / 4)",
        "아이디어 2: 왜 구조 1장이 아니라 5개의 확산 시드(앙상블)를 뽑았을까?",
        10,
        citation="앙상블 방법론 참고 (enFoldX): Lyudovyk O, Levine JA, Greenbaum BD et al., bioRxiv (2026) DOI: 10.64898/2026.07.14.738340.",
    )
    yt = add_card(s, 0.5, 1.18, 12.33, 1.56, title="5-시드 앙상블을 도입한 물리적 이유", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 0.70, yt, 11.9, 0.94, [
        ("가설:", "구조 예측기 1장이 내놓는 단일 스냅샷은 불확실성을 감춥니다. 실제 T세포를 켜는 양성 쌍은 독립적인 5개 시드 모두에서 CDR3 루프가 펩타이드 위에 일관되게 고정되지만(낮은 std), 비특이 쌍은 루프가 시드마다 흔들릴 것이라 보았습니다.", BLACK),
        ("파일럿 검증(n=315 테스트):", "단일 구조(0.492) -> 5-시드 평균+표준편차 선형모델(0.516) -> 3종 모델 앙상블(0.540, AUC₀.₁=0.160)로 순차 상승하며 가설 방향이 입증됐습니다.", BLACK),
    ], font_size=9.7, space_after=6)

    yt = add_card(s, 0.5, 2.92, 6.02, 3.90, title="양성 활성화 쌍 (C00028): 5-시드 루프 수렴", accent=NAVY, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/01_ensemble_POS_C00028.png", 0.65, yt, 5.72, 2.75)
    add_sentences(s, 0.68, 6.24, 5.68, 0.50, [
        "MHC 나선(회색)은 고정되어 있고, 5개 시드에서 예측한 CDR3α/β 루프(주황)가 펩타이드 위로 좁고 일관되게 겹칩니다.",
    ], font_size=9.0)

    yt = add_card(s, 6.81, 2.92, 6.02, 3.90, title="동일 HLA 오답 쌍 (C00040, within-HLA): 루프 분산", accent=AMBER, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/02_ensemble_NEG_C00040.png", 6.96, yt, 5.72, 2.75)
    add_sentences(s, 6.99, 6.24, 5.68, 0.50, [
        "같은 HLA에 결합하는 TCR임에도 펩타이드가 맞지 않아 5개 시드의 CDR3 위치가 사방으로 흩어집니다(큰 표준편차).",
    ], font_size=9.0)

    # =========================================================================
    # SLIDE 11: 아이디어 ③ NMA 용수철 네트워크 강성화
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · 아이디어별 도입 이유와 결과 (3 / 4)",
        "아이디어 3: 정상 모드 해석(NMA)을 통한 결합 전후 계면 강성화 측정",
        11,
        citation="ANM 이론: Atilgan AR, Bahar I et al., Biophys J (2001) DOI: 10.1016/S0006-3495(01)76033-X; 계면 ΔMSF 참고 (mmCSM-PPI): Rodrigues et al., NAR (2021) DOI: 10.1093/nar/gkab273.",
    )
    yt = add_card(s, 0.5, 1.18, 6.90, 5.65, title="왜 NMA를 도입했고 캐치 본드를 어떻게 근사하는가?", accent=NAVY)
    add_sentences(s, 0.68, yt + 0.02, 6.54, 4.95, [
        ("도입 동기 (고속 외력 프록시):", "5,000개 복합체에 전단력을 직접 가하는 분자동역학(Steered MD)을 돌리려면 수개월이 걸립니다. 반면 Cα 비등방성 탄성 네트워크 모델(ANM)은 구조당 약 30밀리초 만에 정확한 진동 모드를 계산합니다.", BLACK),
        ("결합 전후 요동 변화량 (ΔMSF):", "4자 결합 상태와 분리 상태(TCR A+B, pMHC M+P)의 3N×3N 용수철 Hessian 행렬(반경 15 Å)을 각각 대각화하고, 강체 6개 영모드를 뺀 뒤 5 Å 접촉 잔기들의 요동 감소(ΔMSF < 0)를 잽니다.", NAVY),
        ("수평 전단 vs 수직 탄성 비:", "고유벡터를 펩타이드 N→C 수평 전단축과 막 수직축으로 투영해 방향별 변형 민감도(shear_normal_ratio)와 그 5-시드 분산을 추출합니다.", BLACK),
        ("5,000개 대규모 검증 결과:", "전체 복합체의 99.4%가 5개 시드 모두에서 5 Å 직접 접촉을 형성했고, NMA 전단 비율의 시드 간 일관성 단독 지표만으로도 14-펩타이드 macro AUROC 0.587을 기록했습니다.", AMBER),
    ], font_size=9.5, space_after=7)

    yt = add_card(s, 7.63, 1.18, 5.20, 5.65, title="결합 전후 계면 강성화 시각화 (C00028, ΔMSF)", accent=AMBER, bg_color=WHITE)
    add_picture_fit(s, f"{PYMOL}/04_nma_stiffening_C00028.png", 7.78, yt, 4.90, 4.20)
    add_sentences(s, 7.82, 6.06, 4.82, 0.68, [
        ("파란색 = 강성화(ΔMSF < 0):", "결합 후 펩타이드와 맞닿는 CDR3 끝부분의 열적 흔들림이 잠기면서 단단해지고, 바깥쪽 뼈대 루프(빨간색)는 유연하게 남습니다.", BLACK),
    ], font_size=8.9)

    # =========================================================================
    # SLIDE 12: 아이디어 ④ 얕은 앙상블, 랭킹 손실, 2단계 깔때기
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 3 · 아이디어별 도입 이유와 결과 (4 / 4)",
        "아이디어 4: 모델 자유도 통제, 상위 10% 랭킹 손실 & 2단계 깔때기",
        12,
        citation="랭킹 손실함수 및 2단계 깔때기 파이프라인 코드는 src/m19_ranking_funnel.py 및 src/m20_eval_5k.py에 구현되어 있습니다.",
    )
    yt = add_card(s, 0.5, 1.18, 5.95, 2.75, title="왜 딥러닝 대신 얕은 모델 3종을 평균했는가?", accent=NAVY)
    add_sentences(s, 0.68, yt, 5.60, 2.05, [
        ("표본 수 대비 자유도 통제:", "5,000개를 폴딩해도 학습 데이터는 90개 클러스터·3,139개 수준이므로, 깊은 MLP나 GNN을 쓰면 또다시 학습 에피토프만 외우기 쉽습니다.", BLACK),
        ("우리의 보정기 구성:", "학습셋으로만 표준화한 뒤 선형 Ridge 회귀 + 얕은 LightGBM(리프 15개 이하) + RandomForest 확률을 균등 평균해 분산을 낮췄습니다.", BLACK),
    ], font_size=9.5, space_after=7)

    yt = add_card(s, 6.70, 1.18, 6.13, 2.75, title="AUC₀.₁ 직접 최적화를 위한 랭킹 손실 아이디어", accent=AMBER)
    add_sentences(s, 6.88, yt, 5.78, 2.05, [
        ("LogLoss의 한계:", "일반 이진 교차엔트로피는 순위 하위권 오차까지 동등하게 취급하지만, TAP 과제는 상위 10% 안에 양성을 몰아넣는 비대칭 순위가 중요합니다.", BLACK),
        ("파일럿 성과와 남은 과제:", "파일럿 265피처에서는 Asymmetric TopPush + LambdaRank 결합이 AUC₀.₁을 0.168까지 높였으나, 깨끗한 108개 계면 피처에는 아직 미적용 상태입니다.", AMBER),
    ], font_size=9.5, space_after=7)

    yt = add_card(s, 0.5, 4.10, 12.33, 2.73, title="2단계 고속 깔때기 설계 (0.07 ms 서열 필터 -> 21초 정밀 3D 폴딩)", accent=NAVY, bg_color=LIGHT_BG)
    add_sentences(s, 0.70, yt, 11.9, 2.05, [
        ("작동 방식:", "대규모 스크리닝 시 1단계에서 STCRDab 접촉 포텐셜로 0.1 ms 만에 하위 후보를 거르고(임계값은 학습셋 분위수로만 고정), 통과한 후보만 Boltz-2 5-시드와 NMA로 정밀 채점합니다.", BLACK),
        ("5,000개 테스트 트레이드오프 (M20_5k_funnel_summary.csv):", "하위 ~31%를 미리 거르면 GPU 폴딩 연산을 31.3% 절약하면서 전체 피처 기준 macro AUROC가 소폭 상승(0.516 -> 0.531, 양성 재현율 68.1%)합니다.", BLACK),
        ("실전 적용 시 주의점:", "상위 34.5%만 남기도록 너무 좁히면 연산은 65.5% 줄지만 미지 비-STCRDab 항원의 양성 재현율이 34.6%까지 떨어지므로, 보수적 임계값(70–80% 유지)이 안전합니다.", AMBER),
    ], font_size=9.5, space_after=6.5)

    # =========================================================================
    # SLIDE 13: 돌파구 — 스캐폴드 156개 제거
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 5,000개 대규모 검증 핵심 발견",
        "TCR·HLA 배경(스캐폴드) 피처 156개를 제거하자 교차검증 과적합이 사라지고 테스트가 올랐습니다",
        13,
        citation="AF3·Boltz-2 신뢰도 지표가 미세 계면보다 전역 도킹·배경 기하를 크게 반영한다는 최신 연구(McMaster, Deane, Koohy et al., bioRxiv 2026 DOI: 10.64898/2026.07.08.737208)와 일맥상통합니다.",
    )
    add_card(s, 0.5, 1.18, 7.20, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_scaffold_ablation_kr.png", 0.62, 1.32, 6.96, 5.36)

    yt = add_card(s, 7.92, 1.18, 4.91, 2.65, title="버린 156개 배경(스캐폴드) 피처의 정체", accent=AMBER)
    add_sentences(s, 8.10, yt, 4.55, 1.98, [
        ("개별 사슬 자체 점수:", "TCRα, TCRβ, HLA 각각의 pLDDT·PAE·pTM 및 복합체 전역 pTM·PAE.", BLACK),
        ("비-펩타이드 계면 및 크기 변수:", "TCRα–TCRβ, TCR–HLA, HLA–펩타이드 간 지표와 단백질 전체 길이에 비례하는 NMA 고유값(λ₁~₅).", BLACK),
    ], font_size=9.4, space_after=6)

    yt = add_card(s, 7.92, 3.98, 4.91, 2.85, title="남긴 순수 계면 108피처가 이긴 이유", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.10, yt, 4.55, 2.20, [
        ("오직 TCR↔펩타이드 직접 물리(108개):", "enFoldX 계면 신뢰도·접촉(52개) + STCRDab 3D 접촉 에너지(22개) + NMA 계면 강성화·전단비(16개) + 펩타이드 신뢰도 및 ipTM(18개).", BLACK),
        ("인과적 검증:", "배경 156개만 쓰면 CV 0.700 -> 테스트 0.502로 붕괴하지만, 이를 지우자 CV는 0.698->0.666으로 낮아진 대신 8-클러스터 테스트(0.548->0.570)와 within-HLA(0.533->0.560)가 동반 상승했습니다.", NAVY),
    ], font_size=9.2, space_after=6)

    # =========================================================================
    # SLIDE 14: 사후 교란변수 감사
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 통계적 교란변수 사후 감사",
        "사후 감사로 두 가지 착시를 걸러낸 뒤에도 순수 계면 108피처 신호는 유지됩니다",
        14,
        citation="감사 세부 수치 및 펩타이드별 성능은 results/M21_final_summary.csv, M21_per_peptide.csv, M21_audit_checks.json에 기록되어 있습니다.",
    )
    add_card(s, 0.5, 1.18, 7.35, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_audit_comparison_kr.png", 0.62, 1.32, 7.11, 5.36)

    yt = add_card(s, 8.05, 1.18, 4.78, 2.72, title="교란변수 1: NLV 클러스터 + CDR3α 길이 편중", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 8.22, yt, 4.44, 2.08, [
        ("왜 -CDR3α 길이가 0.622를 기록했는가:", "테스트 14종 중 7종이 NLVPMVATV 변이체인데, 이 항원 양성 TCR은 CDR3α 길이가 짧습니다(~12 aa vs 음성 ~14 aa). 무학습 6-표준편차 점수가 0.619를 찍은 것도 std가 길이와 음의 상관(r=-0.206)을 보였기 때문입니다.", BLACK),
        ("엄격 축에서 거품 붕괴:", "길이 대조군은 8-클러스터 0.520, 완전 미지 6종 0.500으로 떨어졌고, 무학습 점수 역시 GILGFVFTL(0.802)을 뺀 비-A*02 6종에선 0.504로 내려앉았습니다.", BLACK),
    ], font_size=9.1, space_after=5.5)

    yt = add_card(s, 8.05, 4.05, 4.78, 2.78, title="계면 전용 108피처가 진짜 물리 신호인 근거", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.22, yt, 4.44, 2.15, [
        ("길이에 기대지 않음:", "순수 계면 108피처는 CDR3α 길이와 오히려 약한 양의 상관(+0.081)을 가지며, 펩타이드별 선형 회귀로 길이를 완전히 지운 뒤에도 8-클러스터 0.573, 완전 미지 6종 0.556으로 성능이 유지·상승했습니다.", BLACK),
        ("V-유전자·펩타이드 동시 통제:", "within-HLA에서 펩타이드·TRAV·TRBV·길이를 모두 통제해도 표준화 회귀계수 +0.389를 기록했습니다.", NAVY),
    ], font_size=9.1, space_after=5.5)

    # =========================================================================
    # SLIDE 15: 5,000개 전체 성적표
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 5,000개 코호트 종합 성적표",
        "동일 테스트셋 (n = 1,857) 전체 모델 및 대조군 최종 비교표",
        15,
        citation="유효 4,996개 복합체(학습 n=3,139, 테스트 n=1,857)에서 테스트 정규화 없이 일괄 평가 (src/m21_final_model.py 재현 결과).",
    )
    add_sentences(s, 0.5, 1.14, 12.33, 0.44, [
        ("정렬 기준: 8-클러스터 Macro AUROC 순:", "특정 항원 편중과 길이 착시를 배제한 8-클러스터와 완전 미지 6종(6-Far)에서 스캐폴드 제거 계면 모델이 일관된 1위를 차지합니다.", BLACK),
    ], font_size=9.8)

    h15 = ["모델 / 절제 실험 구분", "피처 수", "14-펩타이드\nAUROC (AUC₀.₁)", "8-클러스터\nAUROC (AUC₀.₁)", "완전 미지 6종\nAUROC (AUC₀.₁)", "within-HLA", "HLA 편향\n격차"]
    r15 = [
        ["**계면 108d + 길이 잔차 제거 (진단용)**", "108", "0.562 (0.119)", "**0.573 (0.124)**", "**0.556 (0.108)**", "**0.570**", "-0.006"],
        ["**계면 + 접촉표 109d (최종 권장 모델)**", "109", "**0.565** (0.127)", "**0.570** (0.115)", "0.545 (0.087)", "**0.560**", "**-0.002**"],
        ["**순수 계면 전용 108d (100% Boltz-2)**", "108", "0.561 (**0.131**)", "0.568 (**0.120**)", "**0.545 (0.095)**", "0.557", "**+0.006**"],
        ["무학습 6-표준편차 + 0.3×접촉표 (학습 기준)", "0", "0.619 (0.123)", "0.565 (0.101)", "0.504 (0.042)", "0.576", "+0.005"],
        ["무학습 6-표준편차 단독 (학습셋 표준화)", "0", "0.606 (0.103)", "0.558 (0.097)", "0.504 (0.054)", "0.582", "-0.013"],
        ["전체 물리 피처 264d (스캐폴드 포함)", "264", "0.536 (0.100)", "0.553 (0.103)", "0.533 (0.078)", "0.541", "-0.001"],
        ["M13c 전체 enFoldX 212d (스캐폴드 포함)", "212", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533", "+0.007"],
        ["STCRDab 접촉표 단독 (원본 vs 상동체 제외)", "0", "0.545 -> 0.520", "0.537 -> 0.498", "0.499 -> 0.475", "0.506 -> 0.491", "+0.032 -> +0.016"],
        ["ESM-2 미세조정 (서열 언어모델)", "—", "0.497 (0.040)", "0.523 (0.053)", "0.517 (0.050)", "0.486", "+0.063"],
        ["스캐폴드 전용 156d (펩타이드 접촉 제외)", "156", "0.502 (0.095)", "0.520 (0.089)", "0.519 (0.076)", "0.515", "-0.010"],
        ["단순 길이 대조군 (-CDR3α 길이)", "1", "0.622 (0.128)", "0.520 (0.063)", "0.500 (0.043)", "0.582", "-0.042"],
        ["ERGO-II / NetTCR-2.2 / 최근접 검색 (서열)", "—", "0.423–0.529", "0.471–0.495", "0.464–0.509", "0.471–0.519", "-0.112 ~ +0.054"],
    ]
    add_table(s, 0.5, 1.64, 12.33, 0.39, h15, r15, [3.88, 0.65, 1.65, 1.65, 1.75, 1.35, 1.40], highlight_rows={0: "navy", 1: "navy", 2: "navy", 10: "amber"}, font_size=8.6)

    # =========================================================================
    # SLIDE 16: 동료 출발점 및 다음 도약 방향
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 5 · 동료들을 위한 개발 출발점",
        "저장소에서 바로 시작하는 방법과 대회 순위를 높일 4가지 핵심 과제",
        16,
        citation="최신 SOTA 벤치마크 비교: IMMREP25 미지 펩타이드 최고 macro AUC₀.₁ = 0.60 (Richardson et al., bioRxiv 2026); Woods, Altin et al., Sci Adv (2026) DOI: 10.1126/sciadv.aef5674.",
    )
    yt = add_card(s, 0.5, 1.18, 5.20, 5.65, title="저장소(/data/work/dream) 빠른 시작 가이드", accent=NAVY)
    add_sentences(s, 0.68, yt + 0.02, 4.84, 4.90, [
        ("문서 먼저 읽기 (docs/):", "README.md와 docs/01~04 문서가 생물물리학 배경부터 함정, 코드 매핑까지 초심자 눈높이로 정리되어 있습니다.", BLACK),
        ("80초 내 최종 결과 재현:", "python src/m21_final_model.py 를 실행하면 4,996개 복합체의 모든 성적과 감사 수치를 바로 재현합니다.", BLACK),
        ("사전 계산 피처 바로 쓰기:", "enfoldx_features_5k.csv(320열), m12_3d_features_5k.csv(35열), nma_features_5k.csv(50열)을 불러와 바로 새 모델을 실험할 수 있습니다.", BLACK),
        ("5-Fold 교차검증 원칙:", "모델 탐색과 하이퍼파라미터 튜닝은 반드시 학습셋(3,139개) 내부의 미지 클러스터 cv_fold(0~4)에서만 수행하세요.", NAVY),
        ("공통 평가 함수 재사용:", "src/common.py의 auc01()과 src/m19_ranking_funnel.py의 macro_metrics()를 그대로 써야 비교가 정확합니다.", BLACK),
    ], font_size=9.4, space_after=7)

    yt = add_card(s, 5.95, 1.18, 6.88, 5.65, title="동료들이 이어서 공략할 4가지 고효율 개발 방향", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 6.13, yt + 0.02, 6.52, 4.90, [
        ("1. 구조 예측 엔진 고도화 (IMMREP25 격차 0.13 -> 0.60 공략):", "비-A*02 항원과 고변이 CDR 루프 정밀도를 높이기 위해 AlphaFold 3, Chai-1 또는 PIPER 템플릿 기반 공동 폴딩을 적용해 볼 여지가 큽니다.", BLACK),
        ("2. 깨끗한 계면 108피처 위에 랭킹 손실 직접 학습:", "Asymmetric TopPush 랭킹 손실이 파일럿 265피처에서는 AUC₀.₁을 0.168로 끌어올렸으나, 스캐폴드를 뺀 5,000개 108피처셋에는 아직 미적용 상태입니다.", NAVY),
        ("3. 더 직접적인 기계적 전단력·캐치 본드 프록시 개발:", "1단계 통과 상위 후보들에 한해 짧은 GPU 외력 분자동역학(Steered MD / OpenMM 완화)이나 방향성 수소결합 유지율을 측정하는 시도가 유망합니다.", BLACK),
        ("4. 스캐폴드 누수 없는 서열·구조 잔차 융합:", "HLA와 V-유전자 지름길은 철저히 차단한 채, 펩타이드 무관 아미노산 물리쌍 임베딩(ESM 잔기쌍)을 108개 계면 피처와 얕게 융합하는 방향을 권장합니다.", BLACK),
    ], font_size=9.5, space_after=8)

    prs.save(OUT_PPTX)
    print(f"Saved 16-slide Korean PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    build()

