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
        ("이 발표 자료의 목적:", "T세포–항원 예측 분야를 처음 접하는 동료 연구원에게 지금까지 검증한 생물학적 배경, 실패 함정, 그리고 바로 모델 개발을 시작할 수 있는 5,000개 구조 데이터와 최신 파이프라인(M1~M30)을 공유합니다.", NAVY),
        ("핵심 결론 한눈에 보기:", "아미노산 서열만 보는 기존 모델은 미지 항원에서 무작위(0.50)로 무너지는 반면, Boltz-2 4자 5-시드 구조에서 배경 스캐폴드를 지우고 3D RMSD/ΔSASA·연속 에너지·GPU 전단력 파단·within-HLA 차분 랭킹을 결합해 8-클러스터 0.610–0.611, 완전 미지 6종 0.605를 달성했습니다.", BLACK),
    ], font_size=10.2, space_after=8)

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
        ("5,000개 4자 구조 심화 (M21–M30):", "3D RMSD/PDE, ΔSASA 화학, 연속 자유에너지, NMA 강성화, GPU 전단력 시뮬레이션(75,000궤적)을 추출하고 GNN·pMHC 델타 한계를 규명했습니다.", BLACK),
        ("정직한 교란변수 감사:", "14-펩타이드 평균에 숨어 있던 CDR3α 길이 편중과 결정구조 DB 중복을 사후 감사로 밝혀 착시를 배제했습니다.", AMBER),
    ], font_size=9.6, space_after=7)

    yt = add_card(s, 8.9, 2.86, c_w, 3.88, title="3. 동료가 바로 쓸 수 있는 자산", accent=NAVY)
    add_sentences(s, 9.08, yt + 0.04, c_w - 0.36, 3.15, [
        ("사전 추출된 5,000개 피처표:", "4,996개 복합체의 Boltz-2 계면/ΔSASA/RMSD(111열), 연속 자유에너지(64열), NMA 동역학 및 GPU 전단력 피처(60열)가 CSV로 준비되어 있습니다.", BLACK),
        ("표준 평가 하네스:", "펩타이드별 macro AUROC, 동점 안전 AUC₀.₁, 동일·타 HLA 분리, 8-클러스터 및 완전 미지 6종 평가를 스크립트 1개로 재현합니다.", BLACK),
        ("다음 도약 로드맵 (#4·#5):", "상위 구조 예측기(AF3/Chai-1) 교차 검증, 단독 TCR 폴딩 및 비-A*02 다양성 확장이 다음 핵심 과제입니다.", BLACK),
    ], font_size=9.6, space_after=7)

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
        ("핵심 요약:", "엄격한 미지 항원과 동일 HLA 오답(within-HLA) 평가에서 서열 SOTA는 무작위(0.47–0.52)에 머무르나, 4자 3D 계면 물리 + within-HLA 차분 랭킹 파이프라인은 8-클러스터 0.610–0.611, 완전 미지 6종 0.605를 달성합니다.", NAVY),
    ], font_size=10.0, space_after=4)

    headers = ["모델 / 접근 방식", "14-펩타이드\nAUROC (AUC₀.₁)", "8-클러스터\nAUROC (AUC₀.₁)", "완전 미지 6종\nAUROC (AUC₀.₁)", "동일 HLA 구별\n(within-HLA)"]
    rows = [
        ["무작위 추측 기준선 (동전 던지기)", "0.500 (0.050)", "0.500 (0.050)", "0.500 (0.050)", "0.500"],
        ["NetTCR-2.2 / ERGO-II (공식 코드 정직 재학습)", "0.504–0.529", "0.471–0.495", "0.464–0.467", "0.471–0.506"],
        ["ESM-2 미세조정 (단백질 언어모델 35M)", "0.497 (0.040)", "0.523 (0.053)", "0.517 (0.050)", "0.486"],
        ["STCRDab 접촉 포텐셜 단독 (220 결정구조, 무학습)", "0.545 (0.069)", "0.537 (0.064)", "0.499 (0.040)", "0.506"],
        ["전체 Boltz-2 앙상블 (스캐폴드 포함 212피처)", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533"],
        ["1세대 스캐폴드 제거 계면 모델 (M21, 109d)", "0.565 (0.127)", "0.570 (0.115)", "0.545 (0.087)", "0.560"],
        ["**3D 계면·ΔSASA + 물리·전단 결합 (M29b 114d)**", "**0.611 (0.115)**", "**0.611 (0.129)**", "0.597 (0.114)", "**0.590**"],
        ["**within-HLA 차분·랭킹 계면 모델 (M30 103d)**", "**0.610 (0.141)**", "**0.610 (0.132)**", "**0.605 (0.117)**", "**0.590**"],
    ]
    add_table(s, 0.5, 1.74, 12.33, 0.42, headers, rows, [4.73, 1.9, 1.9, 1.9, 1.9], highlight_rows={6: "navy", 7: "navy"}, font_size=9.1)

    yt = add_card(s, 0.5, 5.74, 5.95, 1.12, title="왜 상위 10% 조기 농축도(AUC₀.₁)가 중요한가", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 0.68, yt, 5.60, 0.62, [
        "실제 실험실에서는 예측 점수 최상위 소수 후보만 검증합니다. AUC₀.₁을 서열 모델(0.048–0.055)에서 0.132–0.141로 끌어올리면 상위 10% 내 실제 활성화 쌍 밀도가 약 3배 가까이 늘어납니다.",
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
        ("원칙 1 · 4자 전체 폴딩 & 명시적 3D 물리 추출", NAVY, True, [
            ("pMHC 단독 구조 절대 금지:", "TCR 없이 pMHC 단독 기하 94피처를 넣으면 연속 실수값이 펩타이드 지문으로 악용되어 within-HLA가 0.326–0.371로 추락합니다.", BLACK),
            ("명시적 물리 불변량 > GNN:", "Kabsch 5-시드 3D RMSD, PDE 불확실성, ΔSASA 화학, 연속 vdW/용매화, NMA 강성화 및 GPU 전단력 파단 일관성이 0.610–0.611을 달성한 반면 5-시드 GNN은 0.463–0.464에 그쳤습니다.", BLACK),
        ]),
        ("원칙 2 · 배경 스캐폴드 및 across-HLA 지름길 제거", NAVY, True, [
            ("스캐폴드·전역 신뢰도 삭제:", "배경 156피처만 학습하면 CV 0.700 -> 테스트 0.502로 붕괴합니다. 배경과 전역 신뢰도를 지운 103d 모델은 CV(0.594)->테스트(0.610) 과적합이 완전히 사라집니다.", BLACK),
            ("within-HLA 전용 차분 랭킹:", "학습셋에서 across-HLA 음성을 빼고(M30 withinOnly_rank) 학습하면 6-Far 0.605, within-HLA 0.590, shortcut_gap 절반 감소(+0.041->+0.023)를 동시에 얻습니다.", BLACK),
        ]),
        ("원칙 3 · 루프 길이 및 클러스터 교란변수를 경계한다", AMBER, True, [
            ("-CDR3α 길이 착시 주의:", "테스트 7종이 속한 NLV 변이체군은 공공 TCR의 CDR3α 길이가 짧아, 짧은 루프만 뽑아도 14-펩타이드 평균은 0.622가 되지만 완전 미지 6종에선 0.500으로 무너집니다.", BLACK),
            ("최종 모델은 엄격 통제 통과:", "M29b(114d)와 M30(103d/30d)은 CDR3 길이를 회귀 제거(residLen)한 뒤에도 8-클러스터 0.599–0.607, 6-Far 0.596–0.601을 유지하고 길이·V유전자 통제 회귀계수 +0.366~+0.484를 기록했습니다.", BLACK),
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
        ("3단계 · 심화 3D 계면 물리 추출", AMBER, [
            ("1. 3D RMSD · PDE · ΔSASA (M22):", "Kabsch 3D RMSD/RMSF, PDE 거리 오차, 매몰 표면적 ΔSASA, 수소결합·염다리(103d)를 뽑습니다.", BLACK),
            ("2. 연속 에너지 & 결정표 (M27/M12):", "연속 vdW·차폐 정전기·용매화 에너지(M27)와 STCRDab 3D 접촉 에너지를 추출합니다.", BLACK),
            ("3. NMA & GPU 전단력 (M17b/M28):", "ANM 강성화(ΔMSF)와 75,000궤적 GPU 전단력 파단 일관성(std_*)을 계산합니다.", BLACK),
        ]),
        ("4단계 · 정제 및 차분 랭킹", NAVY, [
            ("스캐폴드·전역신뢰도 제거:", "A·B·M 자체 점수, 전역 conf_score/complex_pde, 학습 내 across-HLA를 제거합니다.", BLACK),
            ("within-HLA 차분 + TopPush (M30):", "(양성 − 동일 HLA 음성) 차분과 비대칭 TopPush(AUC₀.₁ 최적화)를 결합합니다.", BLACK),
            ("최종 일반화 (8-클러스터 0.610–0.611):", "CV->테스트 역전 없이 6-Far 0.605, 30피처 압축 시 shortcut_gap +0.004를 달성합니다.", BLACK),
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
        "아이디어 3: 정상 모드 해석(NMA) & GPU 전단력 캐치 본드 파단 시뮬레이션",
        11,
        citation="ANM: Atilgan et al., Biophys J (2001) DOI: 10.1016/S0006-3495(01)76033-X; ΔMSF: Rodrigues et al. (mmCSM-PPI), NAR (2021) DOI: 10.1093/nar/gkab273; GPU 전단: src/m28_shear_catchbond.py.",
    )
    yt = add_card(s, 0.5, 1.18, 6.90, 5.65, title="왜 NMA와 GPU 전단력 파단 시뮬레이션으로 캐치 본드를 근사했나?", accent=NAVY)
    add_sentences(s, 0.68, yt + 0.02, 6.54, 4.95, [
        ("ANM 스프링 강성화 (M17b, 30 ms/구조):", "결합·분리 상태 Cα 탄성 행렬(반경 15 Å, 6개 영모드 제외)을 풀어 CDR3–펩타이드 5 Å 계면의 요동 억제(ΔMSF < 0)와 전단/수직 탄성비를 측정했습니다.", BLACK),
        ("GPU 전단력 파단 시뮬레이션 (M28, 75,000 궤적):", "RTX 4090에서 694초 만에 25,000개 예측 구조 전체의 MHC 홈을 고정하고 N→C 전단 방향(+/-) 및 수직 박리 방향으로 인장력을 가해 파단 일(work), 반감 파단력(f_rupt50), 변형률, 수직 박리비를 추출했습니다.", NAVY),
        ("왜 5-시드 분산(std_*)이 핵심인가:", "정적 신뢰도 std와 마찬가지로 파단력(-std_shear_f_rupt50_max)과 파단 일(-std_shear_work_max)의 시드 간 일관성이 높을수록 within-HLA 양성을 잘 가려냈습니다.", BLACK),
        ("누수 없는 검증 성과 (M29b):", "학습셋 기준 선별한 M27 자유에너지 + M28 전단력 분산 11개 추가 시 14p 0.611, 8-클러스터 0.611, within-HLA 0.590 (길이 제거 후 6-Far 0.601, gap +0.006)으로 상승했습니다.", AMBER),
    ], font_size=9.3, space_after=6.5)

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
        "아이디어 4: 자유도 통제, within-HLA 차분 랭킹 학습 & GNN 진단 결과",
        12,
        citation="랭킹, pMHC 델타 및 GNN 진단 코드는 src/m23_stage1_eval.py, m24_pmhc_unbound.py, m25b_train_gnn.py, m30_roadmap3_diff_compact.py에 있습니다.",
    )
    yt = add_card(s, 0.5, 1.18, 5.95, 2.75, title="왜 GNN보다 얕은 모델 + 명시적 물리 불변량인가?", accent=NAVY)
    add_sentences(s, 0.68, yt, 5.60, 2.05, [
        ("GNN의 서열 암기 함정 (M25b):", "스캐폴드를 배제해도 노드에 10차원 Atchley 아미노산 특성을 넣은 5-시드 GNN은 90개 학습 항원을 외워 CV 0.673 -> 8-클러스터 0.463, 6-Far 0.441로 붕괴했습니다.", BLACK),
        ("순수 물리 GNN의 한계 (M25c):", "Atchley를 제거하면 암기는 멈추지만(CV 0.502), 3,139개 표본 규모에서는 명시적 ΔSASA·3D RMSD·PDE 불변량(0.610)을 대체하지 못했습니다(0.464).", BLACK),
    ], font_size=9.3, space_after=6.5)

    yt = add_card(s, 6.70, 1.18, 6.13, 2.75, title="within-HLA 차분 & TopPush 랭킹 학습 (M30)", accent=AMBER)
    add_sentences(s, 6.88, yt, 5.78, 2.05, [
        ("학습셋에서 across-HLA 지름길 차단:", "타-HLA 음성을 학습에서 완전히 빼고 (양성 − 동일 HLA 음성) 대칭 차분 손실과 비대칭 TopPush를 함께 최적화합니다.", BLACK),
        ("추가 피처 없는 직접 개선 (M30):", "103개 계면 피처 그대로 withinOnly_rank를 적용하자 6-Far(0.601->0.605), within-HLA(0.583->0.590)가 오르고 shortcut_gap이 절반 이하(+0.041->+0.023)로 줄었습니다.", AMBER),
    ], font_size=9.3, space_after=6.5)

    yt = add_card(s, 0.5, 4.10, 12.33, 2.73, title="단독 pMHC 유도 적합 델타(M24) 및 2단계 고속 깔때기(M20) 진단", accent=NAVY, bg_color=LIGHT_BG)
    add_sentences(s, 0.70, yt, 11.9, 2.05, [
        ("142종 고유 pMHC 단독 폴딩 비교 (M24):", "TCR 결합 시 단독 pMHC 대비 펩타이드 신뢰도 상승(+ratio_plddt_P = 0.560)과 shortcut_gap 축소(+0.001~+0.013)를 입증했으나, 142종 기준선 자유도 한계로 주력 1단계(0.610)보다 8-클러스터가 소폭 낮았습니다(0.597).", BLACK),
        ("2단계 깔때기 (M20):", "STCRDab 접촉표로 하위 31%를 먼저 거르면 GPU 폴딩 연산을 31% 아낄 수 있으나, 미지 비-STCRDab 항원 재현율을 지키려면 상위 70–80% 이상을 통과시키는 보수적 컷오프가 안전합니다.", BLACK),
    ], font_size=9.4, space_after=7)

    # =========================================================================
    # SLIDE 13: 돌파구 — 스캐폴드 156개 제거
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 5,000개 대규모 검증 핵심 도약",
        "배경 과적합(0.52)에서 3D 계면 물리 & within-HLA 차분 랭킹(0.61)까지의 도약",
        13,
        citation="관련 연구 맥락: McMaster et al., bioRxiv (2026) DOI: 10.64898/2026.07.08.737208; 세부 수치: M23b_stage1_ablation.csv, M29b_compact_check.csv, M30_roadmap3_summary.csv.",
    )
    add_card(s, 0.5, 1.18, 7.20, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_scaffold_ablation_kr.png", 0.62, 1.32, 6.96, 5.36)

    yt = add_card(s, 7.92, 1.18, 4.91, 2.65, title="전역 신뢰도와 배경을 버렸을 때 일어난 도약", accent=AMBER)
    add_sentences(s, 8.10, yt, 4.55, 1.98, [
        ("스캐폴드·전역 신뢰도 노이즈:", "V-유전자·HLA 자체 점수와 전역 conf_score·complex_pde는 학습 CV(0.700)만 높이고 테스트(0.502–0.548) 일반화를 막았습니다.", BLACK),
        ("신규 3D 물리 계면 도입(M22/M23):", "Kabsch 3D RMSD·PDE·ΔSASA·화학접촉 103d + 랭킹 적용으로 8-클러스터 0.607–0.611, 6-Far 0.601–0.603으로 급등했습니다.", BLACK),
    ], font_size=9.2, space_after=6)

    yt = add_card(s, 7.92, 3.98, 4.91, 2.85, title="연속 에너지·전단력·차분 학습 결합 성과", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.10, yt, 4.55, 2.20, [
        ("단일 물리 신호 검증 (within-HLA):", "-rmsd3d_pep_cdr3a_mean(0.594), -mean_e_tcr_P_vdw_attr(0.575), -std_rev_work_rupt(0.571) 모두 물리 방향과 일치합니다.", BLACK),
        ("과적합 격차 완전 해소:", "M29b(물리/전단 114d -> 8cl 0.611)와 M30(withinOnly 103d -> 6-Far 0.605, within 0.590) 모두 테스트가 CV보다 높아졌습니다.", NAVY),
    ], font_size=9.2, space_after=6)

    # =========================================================================
    # SLIDE 14: 사후 교란변수 감사
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 통계적 교란변수 사후 감사",
        "사후 감사로 길이 착시를 거른 뒤에도 최신 M29b·M30 모델의 순수 신호는 건재합니다",
        14,
        citation="전체 감사 수치는 results/M21_final_summary.csv, M29b_compact_check.csv, M30_roadmap3_summary.csv, M30_roadmap3_audit.json에 저장되어 있습니다.",
    )
    add_card(s, 0.5, 1.18, 7.35, 5.65, bg_color=WHITE, border_color=BORDER)
    add_picture_fit(s, f"{FIGS}/chart_audit_comparison_kr.png", 0.62, 1.32, 7.11, 5.36)

    yt = add_card(s, 8.05, 1.18, 4.78, 2.72, title="교란변수: NLV 클러스터 + CDR3α 길이 편중", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 8.22, yt, 4.44, 2.08, [
        ("왜 -CDR3α 길이가 0.622를 기록했는가:", "테스트 14종 중 절반이 NLVPMVATV 변이체인데 공공 TCR의 CDR3α 길이가 짧아, 무학습 6-표준편차 점수(0.619) 역시 길이 효과의 영향을 크게 받았습니다.", BLACK),
        ("엄격 축에서 거품 붕괴:", "길이 대조군은 8-클러스터 0.520, 완전 미지 6종 0.500으로 떨어졌고, 무학습 점수 역시 비-A*02 6종에서는 0.504에 머물렀습니다.", BLACK),
    ], font_size=9.1, space_after=5.5)

    yt = add_card(s, 8.05, 4.05, 4.78, 2.78, title="최종 M29b·M30 모델이 진짜 물리 신호인 근거", accent=NAVY, bg_color=NAVY_SOFT)
    add_sentences(s, 8.22, yt, 4.44, 2.15, [
        ("길이 잔차 제거 후에도 압도적:", "펩타이드별 CDR3 길이를 선형 제거(residLen)해도 M30 103d는 8-클러스터 0.599·6-Far 0.600을, M29b 114d는 0.607·0.601(gap +0.006)을 유지합니다.", BLACK),
        ("최저 편향 + 최고 통제 회귀계수:", "30피처 압축 모델은 shortcut_gap +0.004에 길이·V유전자 통제 회귀계수 +0.484를, M30 103d는 +0.366을 기록했습니다.", NAVY),
    ], font_size=9.1, space_after=5.5)

    # =========================================================================
    # SLIDE 15: 5,000개 전체 성적표
    # =========================================================================
    s = add_blank_slide(
        prs,
        "Part 4 · 5,000개 코호트 종합 성적표",
        "동일 테스트셋 (n = 1,857) 전체 진화 모델 및 대조군 최종 비교표 (M1~M30)",
        15,
        citation="유효 4,996개 복합체(학습 n=3,139, 테스트 n=1,857)에서 테스트 정규화 없이 일괄 평가 (M21, M23b, M29b, M30 결과 통합).",
    )
    add_sentences(s, 0.5, 1.14, 12.33, 0.44, [
        ("서열 붕괴부터 M30까지 전체 궤적:", "14-펩타이드뿐 아니라 독립 8-클러스터, 완전 미지 6종(6-Far), 동일 HLA 오답 구별 및 HLA 편향 격차를 모두 비교했습니다.", BLACK),
    ], font_size=9.8)

    h15 = ["모델 / 실험 단계 구분", "피처 수", "14-펩타이드\nAUROC (AUC₀.₁)", "8-클러스터\nAUROC (AUC₀.₁)", "완전 미지 6종\nAUROC (AUC₀.₁)", "within-HLA", "HLA 편향\n격차"]
    r15 = [
        ["**M30 within-HLA 차분·랭킹 (103d 주력)**", "103", "**0.610 (0.141)**", "**0.610** (0.132)", "**0.605** (0.117)", "**0.590**", "+0.023"],
        ["**M29b 물리·전단 train 선별 (114d)**", "114", "**0.611** (0.115)", "**0.611** (0.129)", "0.597 (0.114)", "**0.590**", "+0.029"],
        ["**M23 3D 계면·ΔSASA 랭킹 (111d / 103d)**", "111/103", "0.599–0.604", "**0.607–0.611** (0.138)", "0.601–0.603 (**0.129**)", "0.583–0.588", "+0.028–+0.041"],
        ["M29b 114d + 길이 잔차 제거 (진단용)", "114", "0.593 (0.104)", "0.607 (0.130)", "0.601 (0.122)", "0.593", "**+0.006**"],
        ["**M30 30피처 압축 차분 (최저 편향)**", "30", "0.573 (0.107)", "0.596 (0.126)", "0.579 (0.079)", "0.572", "**+0.004**"],
        ["M24 계면 + 142종 pMHC 델타 (랭킹)", "121", "0.599 (0.112)", "0.597 (0.121)", "0.592 (0.111)", "0.582", "+0.013"],
        ["M21 1세대 스캐폴드 제거 계면 모델", "109", "0.565 (0.127)", "0.570 (0.115)", "0.545 (0.087)", "0.560", "-0.002"],
        ["무학습 6-표준편차 + 0.3×접촉표", "0", "0.619 (0.123)", "0.565 (0.101)", "0.504 (0.042)", "0.576", "+0.005"],
        ["M13c 전체 Boltz-2 앙상블 (배경 포함)", "212", "0.541 (0.098)", "0.548 (0.104)", "0.539 (0.087)", "0.533", "+0.007"],
        ["배경 전용 (156d) / 길이 대조군 (-lenA)", "156/1", "0.502 / 0.622", "0.520 / 0.520", "0.519 / 0.500", "0.515 / 0.582", "-0.010 / -0.042"],
        ["M25b/c 5-시드 계면 GNN (Atchley / 순수)", "—", "0.503 / 0.344", "0.463 / 0.464", "0.441 / 0.485", "0.483 / 0.424", "+0.030 / +0.008"],
        ["ERGO-II / NetTCR-2.2 / ESM-2 (서열)", "—", "0.497–0.529", "0.471–0.523", "0.464–0.517", "0.471–0.506", "-0.008 ~ +0.063"],
    ]
    add_table(s, 0.5, 1.64, 12.33, 0.39, h15, r15, [3.95, 0.65, 1.63, 1.65, 1.72, 1.33, 1.40], highlight_rows={0: "navy", 1: "navy", 2: "navy", 4: "navy", 9: "amber"}, font_size=8.4)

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
        ("문서 먼저 읽기:", "README.md, docs/01~04, OVERNIGHT_PROGRESS.md, IMPROVEMENT_ROADMAP.md에 모든 실험 배경과 결과가 정리되어 있습니다.", BLACK),
        ("주력 모델 즉시 재현:", "python src/m30_roadmap3_diff_compact.py (0.610) 또는 src/m29b_compact_check.py (0.611)를 실행하세요.", BLACK),
        ("사전 계산 5,000개 물리 피처표:", "extra_3d_features_5k.csv(112열), physics_energy_5k.csv(65열), shear_catchbond_5k.csv(61열), nma_features_5k.csv를 바로 활용하세요.", BLACK),
        ("5-Fold 교차검증 원칙:", "탐색과 튜닝은 반드시 학습셋(3,139개) 내부의 미지 클러스터 cv_fold(0~4)에서만 수행하세요.", NAVY),
    ], font_size=9.3, space_after=8)

    yt = add_card(s, 5.95, 1.18, 6.88, 5.65, title="0.61을 넘어 순위를 높일 다음 고효율 개발 방향 (로드맵 #4·#5)", accent=AMBER, bg_color=AMBER_SOFT)
    add_sentences(s, 6.13, yt + 0.02, 6.52, 4.90, [
        ("1. 다중 구조생성기 교차 검증 (로드맵 #4a):", "포즈 오차가 큰 NLV*·KLGGALQAK 상위 후보에 AlphaFold 3 또는 Chai-1을 병행해 구조 일관성(RMSD 교차 검증)을 잽니다(IMMREP25 0.60 AUC₀.₁ 수준 추격).", BLACK),
        ("2. 단독 TCR(A+B) 폴딩 & 유도적합 비용 (로드맵 #4b):", "pMHC 142종 델타처럼 비결합 TCR 자체를 폴딩해 결합 전 CDR3 루프 사전정렬(엔트로피 손실) 여부를 측정합니다.", BLACK),
        ("3. 비-A*02 HLA 다양성 & 기능적 활성화 데이터 (로드맵 #5):", "IEDB 활성화 어세이 데이터를 통합하고 비-A*02 중심 추가 5k 폴딩으로 90-클러스터 학습 병목을 돌파합니다.", NAVY),
        ("4. M30 차분 랭킹 + M29b 물리/전단 최종 결합:", "withinOnly_rank(M30)에 train-only 선별 물리·전단 피처를 합쳐 shortcut_gap < 0.01과 0.61+ 성능을 동시에 달성하는 튜닝을 권장합니다.", BLACK),
    ], font_size=9.3, space_after=7.5)

    prs.save(OUT_PPTX)
    print(f"Saved 16-slide Korean PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    build()

