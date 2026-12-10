#!/usr/bin/env python
"""Hand-built SVG schematics for results/TCELL_ACTIVATION.md.

No plotting library: every figure is emitted as plain SVG so it renders
identically in a markdown previewer, a browser and the published deck.
Korean text uses Noto Sans CJK KR (verified installed) with fallbacks.
"""
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "figs")
os.makedirs(OUT, exist_ok=True)

FS = 1.16   # global type scale for the figures
LHS = 1.13  # matching line-height scale

FONT = "Noto Sans CJK KR, Noto Sans KR, Malgun Gothic, AppleGothic, sans-serif"

# palette: muted, print-safe, colour-blind distinguishable
INK = "#1d2430"
MUTE = "#5b6676"
LINE = "#c3ccd8"
BG = "#ffffff"
PANEL = "#f5f7fa"
BLUE = "#2f6fb5"     # established / supported
RED = "#c0392b"      # contested / counter-evidence
AMBER = "#c98a16"    # assumption
GREEN = "#2e7d57"    # our project
VIOLET = "#6c4bb0"


def doc(w, h, body, title):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}">\n'
        f'<title>{title}</title>\n'
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n'
        f'<g font-family="{FONT}" fill="{INK}">\n{body}\n</g>\n</svg>\n'
    )


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def txt(x, y, s, size=13, fill=None, anchor="start", weight="400", style=None, op=None):
    size = round(size * FS, 2)
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    f = f' fill="{fill}"' if fill else ""
    w = f' font-weight="{weight}"' if weight != "400" else ""
    st = f' font-style="{style}"' if style else ""
    o = f' opacity="{op}"' if op else ""
    return f'<text x="{x}" y="{y}" font-size="{size}"{a}{f}{w}{st}{o}>{esc(s)}</text>\n'


def box(x, y, w, h, fill=PANEL, stroke=LINE, r=6, sw=1, op=None):
    o = f' opacity="{op}"' if op else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{o}/>\n')


def line(x1, y1, x2, y2, stroke=LINE, sw=1, dash=None, cap="round"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="{cap}"{d}/>\n')


def arrowdefs():
    out = "<defs>\n"
    for name, col in [("aInk", INK), ("aRed", RED), ("aBlue", BLUE),
                      ("aMute", MUTE), ("aGreen", GREEN), ("aAmber", AMBER)]:
        out += (f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" '
                f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>\n')
    out += "</defs>\n"
    return out


def arrow(x1, y1, x2, y2, stroke=INK, sw=1.4, marker="aInk", dash=None, both=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s = f' marker-start="url(#{marker})"' if both else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
            f'stroke-width="{sw}"{d} marker-end="url(#{marker})"{s}/>\n')


def tw(s, size):
    """Approximate rendered width in px. CJK glyphs are full-width, latin ~0.55 em."""
    size = size * FS
    w = 0.0
    for ch in s:
        o = ord(ch)
        if 0x1100 <= o <= 0x11FF or 0x2E80 <= o <= 0xA4CF or 0xAC00 <= o <= 0xD7A3 or 0xFF00 <= o <= 0xFF60:
            w += 1.0
        elif ch == " ":
            w += 0.30
        elif ch in "·—–…【】()「」":
            w += 0.60
        else:
            w += 0.56
    return w * size


def wrapw(x, y, s, size=12, px=160, lh=16, fill=None, weight="400", anchor="start"):
    """Greedy wrap to a pixel width. Returns (svg, n_lines)."""
    lh = lh * LHS
    lines, cur = [], ""
    for word in s.split(" "):
        cand = (cur + " " + word).strip()
        if cur and tw(cand, size) > px:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    out = ""
    for i, l in enumerate(lines):
        out += txt(x, y + i * lh, l, size=size, fill=fill, weight=weight, anchor=anchor)
    return out, len(lines)


def wrap(x, y, s, size=12, width=38, lh=16, fill=None, weight="400", anchor="start"):
    """Character-count wrap kept for call sites that were tuned against it."""
    return wrapw(x, y, s, size=size, px=width * size * 0.82, lh=lh,
                 fill=fill, weight=weight, anchor=anchor)


def badge(x, y, label, col):
    w = 8 + len(label) * 11 * FS
    s = box(x, y - 12, w, 17, fill=col, stroke=col, r=8)
    s += txt(x + w / 2, y + 1, label, size=10.5, fill="#ffffff", anchor="middle", weight="700")
    return s, w


# ----------------------------------------------------------------- figure 0
def fig0_core():
    """Opening page: the minimum a competitor needs, in plain words."""
    W, H = 1040, 678
    b = arrowdefs()
    b += txt(28, 34, "대회 참가에 필요한 최소 지식", 17, weight="700")
    b += txt(28, 56, "용어 네 개와 사실 세 개면 충분하다. 나머지는 이 문서 뒤쪽의 배경이다.",
             12.5, fill=MUTE)

    # ------------------------------------------------- (1) what is asked
    b += box(28, 78, 984, 168, fill=PANEL, stroke=LINE)
    b += txt(44, 102, "① 대회가 묻는 것", 13.5, fill=BLUE, weight="700")

    ins = [
        ("TCR α 서열", "T세포 표면 수용체의 한쪽"),
        ("TCR β 서열", "그 수용체의 다른 한쪽"),
        ("펩타이드", "병원체·암에서 잘린 8~11글자"),
        ("HLA 유형", "펩타이드를 들고 보여주는 단백질"),
    ]
    for i, (name, note) in enumerate(ins):
        y = 116 + i * 24
        b += box(46, y, 126, 20, fill="#ffffff", stroke=LINE, r=4)
        b += txt(52, y + 14, name, 11, weight="700")
        b += txt(180, y + 14, note, 10.5, fill=MUTE)

    b += arrow(470, 150, 512, 150, stroke=INK, sw=1.6)
    b += box(520, 124, 120, 52, fill="#ffffff", stroke=VIOLET, r=6, sw=1.6)
    b += txt(580, 148, "우리 모델", 13, anchor="middle", fill=VIOLET, weight="700")
    b += txt(580, 165, "입력 서열 4개", 10, anchor="middle", fill=MUTE)
    b += arrow(648, 150, 690, 150, stroke=INK, sw=1.6)
    b += box(698, 118, 300, 64, fill="#ffffff", stroke=BLUE, r=6, sw=1.6)
    b += txt(712, 140, "0 ~ 1 점수 하나", 13, fill=BLUE, weight="700")
    t, _ = wrapw(712, 158, "이 T세포가 이 항원에 반응하겠는가", size=11, px=274, lh=14, fill=MUTE)
    b += t

    b += txt(44, 228, "채점은 순위만 본다 — 반응하는 쌍을 반응하지 않는 쌍보다 "
             "높게 매기면 된다. 점수의 절대값은 중요하지 않다.", 11.5, fill=MUTE)

    # ------------------------------------------------- (2) why it is hard
    b += txt(28, 280, "② 알아야 할 사실은 세 가지뿐이다", 13.5, fill=RED, weight="700")

    cards = [
        (28, 292, "붙는 것과 켜지는 것은 다르다",
         "펩타이드 한 글자가 바뀌면 반응이 갈린다. 그런데 붙는 세기는 거의 그대로다. "
         "T세포는 ‘세게 붙으면 켠다’로 판단하지 않는다.",
         "그래서 결합을 잘 맞혀도 활성화는 틀릴 수 있다."),
        (357, 292, "공개 데이터는 ‘붙느냐’만 담고 있다",
         "우리가 쓸 수 있는 데이터와 공개 모델은 전부 결합·특이성을 다룬다. "
         "활성화를 직접 학습한 공개 모델은 사실상 없다.",
         "우리가 만드는 건 전부 대리지표다."),
        (686, 292, "답의 일부는 서열 밖에 있다",
         "같은 서열 조합도 세포의 상태와 주변 분자에 따라 반응이 달라진다. "
         "그 성분은 서열만으로는 닿지 않는다.",
         "그래서 성능 상한 자체가 낮다."),
    ]
    for x, y, title, body_t, punch in cards:
        b += box(x, y, 326, 168, fill="#ffffff", stroke=LINE, r=7)
        tt, n = wrapw(x + 16, y + 26, title, size=12.5, px=296, lh=17, weight="700")
        b += tt
        bt, _ = wrapw(x + 16, y + 26 + n * 17 + 10, body_t, size=11, px=296, lh=16, fill=MUTE)
        b += bt
        b += line(x + 16, y + 128, x + 310, y + 128, stroke=LINE, sw=1)
        pt, _ = wrapw(x + 16, y + 148, punch, size=11, px=296, lh=15, fill=RED, weight="700")
        b += pt

    # one-letter illustration inside card 1 is kept textual on purpose

    # ------------------------------------------------- (3) realistic target
    b += box(28, 482, 984, 172, fill=PANEL, stroke=LINE)
    b += txt(44, 508, "③ 그래서 현실적인 목표", 13.5, fill=GREEN, weight="700")

    ax0, ax1, ay = 70, 700, 570
    b += line(ax0, ay, ax1, ay, stroke=INK, sw=1.6)
    def X(v):
        return ax0 + (v - 0.48) / (0.70 - 0.48) * (ax1 - ax0)
    for v in (0.50, 0.55, 0.60, 0.65, 0.70):
        b += line(X(v), ay, X(v), ay + 7, stroke=MUTE, sw=1)
        b += txt(X(v), ay + 22, f"{v:.2f}", 10.5, fill=MUTE, anchor="middle")
    b += txt(ax0, ay + 44, "처음 보는 항원에서의 성적 (AUROC, 1.0이 완벽)", 11, fill=MUTE)

    marks = [
        (0.50, "무작위", MUTE, -46),
        (0.573, "우리 최고 (누수 없음)", RED, -46),
        (0.66, "공개 보고 중 최고", GREEN, -46),
    ]
    for v, lab, col, dy in marks:
        b += line(X(v), ay - 34, X(v), ay - 4, stroke=col, sw=2)
        b += f'<circle cx="{X(v):.0f}" cy="{ay - 4}" r="4.5" fill="{col}"/>\n'
        b += txt(X(v), ay + dy, lab, 11, anchor="middle", fill=col, weight="700")

    b += box(730, 516, 282, 112, fill="#ffffff", stroke=GREEN, r=7)
    t, _ = wrapw(746, 540, "완벽을 노리는 문제가 아니다. 무작위보다 "
                 "확실히 나은 점수를, 처음 보는 항원에서도 안정적으로 내는 것이 목표다.",
                 size=11.5, px=252, lh=16)
    b += t
    b += txt(746, 616, "이 간극은 우리 실력이 아니라 문제의 성질이다.",
             11, fill=GREEN, weight="700")

    return doc(W, H, b, "대회 참가에 필요한 최소 지식")

# ------------------------------------------------------------ figure: mech
def fig_mech():
    """The currently best-supported account, as five drawn steps."""
    W, H = 1040, 812
    b = arrowdefs()
    b += txt(28, 34, "지금 가장 잘 받아들여지는 그림", 17, weight="700")
    b += txt(28, 56, "결합 하나로 켜지는 게 아니라, 다섯 단계가 겹쳐서 켜진다.",
             12.5, fill=MUTE)

    BW, BH = 300, 112
    bx, tx = 72, 396
    y0, pitch = 86, 126

    PINK, PINKS = "#f0dede", "#c08f8f"
    MEMB, MEMBS = "#dce6f2", "#9fb4cc"

    def base(y, apc=True, blabel=True):
        """Two membranes and their labels."""
        g = box(bx, y, BW, BH, fill="#fcfdfe", stroke=LINE, r=6)
        if apc:
            g += box(bx + 10, y + 12, BW - 20, 8, fill=PINK, stroke=PINKS, r=2)
            g += txt(bx + 12, y + 9, "항원제시세포", 8.5, fill=MUTE)
        g += box(bx + 10, y + 76, BW - 20, 8, fill=MEMB, stroke=MEMBS, r=2)
        if blabel:
            g += txt(bx + 12, y + 106, "T세포", 8.5, fill=MUTE)
        return g

    def tcr(cxx, y, open_=False, tails=True, label=True):
        """pMHC above, TCR-CD3 below, optionally in the open conformation."""
        g = box(cxx - 17, y + 21, 34, 17, fill=PINK, stroke=PINKS, r=3)
        g += box(cxx - 11, y + 36, 22, 5, fill="#8e5a5a", stroke="none", r=2)
        g += box(cxx - 13, y + 42, 26, 34, fill="#d8e4f3", stroke=BLUE, r=3)
        spread = 7 if open_ else 0
        col = GREEN if open_ else BLUE
        for sgn in (-1, 1):
            gx = cxx + sgn * (19 + spread)
            g += (f'<rect x="{gx - 4.5}" y="{y + 54}" width="9" height="24" rx="2" '
                  f'fill="#e8eef7" stroke="{col}" transform="rotate({sgn * spread * 1.6} '
                  f'{gx} {y + 66})"/>\n')
            if tails:
                ty = y + 84
                if open_:
                    g += line(gx, ty, gx + sgn * 16, ty + 14, stroke=col, sw=1.8)
                else:
                    g += line(gx, ty, gx + sgn * 13, ty + 2, stroke=col, sw=1.8)
        if label:
            g += txt(cxx + 24, y + 28, "펩타이드–HLA", 9, fill="#8e5a5a")
            g += txt(cxx, y + 62, "TCR", 9.5, anchor="middle", fill=BLUE, weight="700")
            g += txt(cxx + 36, y + 70, "CD3", 8.5, fill=col)
        return g

    # ---------------------------------------------------------------- step 1
    def c1(y):
        g = base(y)
        g += tcr(bx + 120, y)
        g += txt(bx + 206, y + 50, "결합력은 약하다", 9.5, fill=MUTE)
        g += txt(bx + 206, y + 64, "붙어도 아직", 9.5, fill=MUTE)
        g += txt(bx + 206, y + 76, "아무 일도 없다", 9.5, fill=MUTE)
        g += txt(bx + 128, y + 106, "꼬리는 막에 붙어 차폐", 8.5,
                 anchor="middle", fill=MUTE)
        return g

    # ---------------------------------------------------------------- step 2
    def c2(y):
        g = box(bx, y, BW, BH, fill="#fcfdfe", stroke=LINE, r=6)
        # APC membrane bulges up on the right so CD45 cannot fit on the left
        g += (f'<path d="M{bx + 10} {y + 20} L{bx + 150} {y + 20} '
              f'C{bx + 180} {y + 20} {bx + 180} {y + 2} {bx + 212} {y + 2} '
              f'L{bx + 290} {y + 2}" fill="none" stroke="{PINKS}" '
              f'stroke-width="7" stroke-linecap="round" opacity="0.85"/>\n')
        g += box(bx + 10, y + 76, BW - 20, 8, fill=MEMB, stroke=MEMBS, r=2)
        g += tcr(bx + 74, y + 8, tails=False, label=False)
        g += txt(bx + 74, y + 106, "13~15 nm", 9, anchor="middle", fill=BLUE, weight="700")
        # CD45: tall, excluded
        g += box(bx + 150, y + 30, 13, 46, fill="#efe2f5", stroke=VIOLET, r=3)
        g += txt(bx + 164, y + 106, "CD45 ~50 nm", 9, anchor="middle", fill=VIOLET)
        g += arrow(bx + 170, y + 50, bx + 210, y + 50, stroke=VIOLET, sw=1.8, marker="aMute")
        g += box(bx + 222, y + 24, 13, 52, fill="#efe2f5", stroke=VIOLET, r=3)
        g += txt(bx + 196, y + 20, "밀려난다", 9.5, fill=VIOLET, weight="700")
        g += txt(bx + 14, y + 40, "✕ 못 들어옴", 9.5, fill=RED, weight="700")
        return g

    # ---------------------------------------------------------------- step 3
    def c3(y):
        g = base(y)
        g += tcr(bx + 96, y, label=False)
        g += arrow(bx + 60, y + 84, bx + 60, y + 100, stroke=AMBER, sw=2.4, marker="aAmber")
        g += txt(bx + 40, y + 98, "pN", 9.5, fill=AMBER, weight="700")
        g += txt(bx + 110, y + 106, "액틴이 아래로 당긴다", 8.5, anchor="middle", fill=MUTE)
        # inset: lifetime vs force
        ix, iy, iw, ih = bx + 168, y + 18, 118, 66
        g += box(ix, iy, iw, ih, fill=PANEL, stroke=LINE, r=4)
        g += line(ix + 16, iy + ih - 14, ix + iw - 8, iy + ih - 14, stroke=MUTE, sw=1)
        g += line(ix + 16, iy + 10, ix + 16, iy + ih - 14, stroke=MUTE, sw=1)
        g += (f'<path d="M{ix + 16} {iy + 44} Q{ix + 44} {iy + 12} {ix + 68} {iy + 20} '
              f'T{ix + 108} {iy + 46}" fill="none" stroke="{GREEN}" stroke-width="2.2"/>\n')
        g += (f'<path d="M{ix + 16} {iy + 40} Q{ix + 50} {iy + 50} {ix + 108} {iy + 52}" '
              f'fill="none" stroke="{RED}" stroke-width="2" stroke-dasharray="4 3"/>\n')
        g += txt(ix + 70, iy + 14, "진짜 항원", 8.5, fill=GREEN, weight="700")
        g += txt(ix + 30, iy + 62, "가짜", 8.5, fill=RED)
        g += txt(ix + 8, iy + 24, "수명", 8.5, fill=MUTE)
        return g

    # ---------------------------------------------------------------- step 4
    def c4(y):
        g = base(y, apc=False, blabel=False)
        g += box(bx + 10, y + 12, BW - 20, 8, fill=PINK, stroke=PINKS, r=2)
        g += tcr(bx + 70, y, label=False)
        g += txt(bx + 70, y + 106, "닫힘 (쉬는 상태)", 9.5, anchor="middle", fill=MUTE)
        g += arrow(bx + 128, y + 58, bx + 164, y + 58, stroke=INK, sw=1.8)
        g += tcr(bx + 226, y, open_=True, label=False)
        g += txt(bx + 226, y + 106, "열림 (활성 가능)", 9.5, anchor="middle",
                 fill=GREEN, weight="700")
        g += txt(bx + 146, y + 46, "항원+힘", 9, anchor="middle", fill=INK)
        return g

    # ---------------------------------------------------------------- step 5
    def c5(y):
        g = base(y, apc=False, blabel=False)
        g += box(bx + 10, y + 12, BW - 20, 8, fill=PINK, stroke=PINKS, r=2)
        g += tcr(bx + 70, y, open_=True, label=False)
        for sgn, gx in ((-1, bx + 70 - 26 - 16), (1, bx + 70 + 26 + 16)):
            g += f'<circle cx="{gx}" cy="{y + 98}" r="7" fill="{AMBER}"/>\n'
            g += txt(gx, y + 101, "P", 9, anchor="middle", fill="#ffffff", weight="700")
        g += arrow(bx + 136, y + 92, bx + 166, y + 92, stroke=INK, sw=1.6)
        g += box(bx + 172, y + 74, 46, 24, fill="#e8eef7", stroke=BLUE, r=4)
        g += txt(bx + 195, y + 90, "ZAP-70", 9, anchor="middle", fill=BLUE, weight="700")
        g += arrow(bx + 222, y + 86, bx + 240, y + 86, stroke=INK, sw=1.4)
        g += (f'<path d="M{bx + 246} {y + 94} L{bx + 262} {y + 94} L{bx + 268} {y + 44} '
              f'L{bx + 290} {y + 44}" fill="none" stroke="{GREEN}" stroke-width="2.4"/>\n')
        g += txt(bx + 272, y + 36, "출력", 9, anchor="middle", fill=GREEN, weight="700")
        return g

    steps = [
        (c1, "약하게 붙는다",
         "TCR이 펩타이드를 들고 있는 HLA에 붙는다. 결합력 자체는 약하고, 붙었다는 "
         "사실만으로는 아무것도 켜지지 않는다. 신호를 내는 CD3 꼬리는 아직 막에 붙어 "
         "가려져 있다."),
        (c2, "끄는 효소가 밀려난다",
         "결합한 복합체의 높이는 13~15 nm다. 신호를 끄는 효소 CD45는 ~50 nm로 훨씬 "
         "커서 그 좁은 틈에 들어오지 못하고 바깥으로 밀려난다. 그 자리만 켜는 쪽으로 "
         "균형이 기운다."),
        (c3, "세포가 당긴다",
         "T세포는 결합을 가만히 두지 않고 세포골격으로 pN 단위로 당긴다. 진짜 항원은 "
         "당길수록 오히려 더 오래 버티고(초록), 가짜는 당기는 즉시 떨어진다(빨강). "
         "작던 차이가 크게 벌어진다."),
        (c4, "수용체가 열린다",
         "버티는 동안 수용체 복합체가 닫힌 형태에서 열린 형태로 바뀐다. 형태를 고정해 "
         "두면 활성화가 되지 않는다 — 곁다리가 아니라 원인임이 실험으로 확인된 단계다."),
        (c5, "안쪽 꼬리가 켜지고 증폭된다",
         "열리면 세포 안쪽 꼬리가 막에서 풀려 인산화되고(P), ZAP-70부터 하류가 차례로 "
         "켜진다. 이어지는 회로가 약한 차이를 날카로운 켜짐/꺼짐으로 바꾼다."),
    ]
    for i, (draw, title, body_t) in enumerate(steps):
        y = y0 + i * pitch
        b += f'<circle cx="44" cy="{y + BH / 2}" r="15" fill="{INK}"/>\n'
        b += txt(44, y + BH / 2 + 5, str(i + 1), 14, anchor="middle",
                 fill="#ffffff", weight="700")
        b += draw(y)
        b += txt(tx, y + 30, title, 14.5, weight="700")
        t, _ = wrapw(tx, y + 54, body_t, size=11.8, px=616, lh=17, fill=MUTE)
        b += t
        if i < len(steps) - 1:
            b += line(44, y + BH + 4, 44, y + pitch - 4, stroke=LINE, sw=2)

    yb = y0 + 5 * pitch + 2
    b += box(28, yb, 984, 72, fill="#eef4f1", stroke=GREEN, r=8)
    b += txt(46, yb + 28, "판정 기준은 ‘얼마나 세게 붙나’가 아니다.",
             13.5, fill=GREEN, weight="700")
    b += txt(46, yb + 52,
             "‘힘을 받으면서 얼마나 버티는가’, 그리고 ‘그게 수용체의 형태를 바꾸는가’이다. "
             "2~4단계가 판별의 핵심이고, 서열에서 바로 읽히지 않는 부분도 여기다.",
             12, fill=INK)

    return doc(W, H, b, "T세포 활성화 — 현재 가장 잘 받아들여지는 메커니즘")

# ----------------------------------------------------------------- figure 1
def fig1_timeline():
    W, H = 1040, 560
    b = arrowdefs()
    b += txt(28, 34, "아이디어의 계보 — 각 전환점에서 무엇이 바뀌었나", 17, weight="700")
    b += txt(28, 56, "판정 기준이 ‘친화도 → 체류시간 → 힘–수명 곡선 → 형태 전환’으로 옮겨왔다.", 12.5, fill=MUTE)

    y0, x0, x1 = 302, 60, 1010
    yr0, yr1 = 1994.0, 2026.0

    def X(yr):
        return x0 + (yr - yr0) / (yr1 - yr0) * (x1 - x0)

    b += box(X(1994), y0 - 7, X(2008) - X(1994), 14, fill="#eef3fa", stroke="none", r=0)
    b += box(X(2008), y0 - 7, X(2018) - X(2008), 14, fill="#fdf3e6", stroke="none", r=0)
    b += box(X(2018), y0 - 7, X(2026) - X(2018), 14, fill="#f2eefa", stroke="none", r=0)
    b += line(x0, y0, x1, y0, stroke=INK, sw=2)
    for yr in (1995, 2000, 2005, 2010, 2015, 2020, 2025):
        b += line(X(yr), y0 + 8, X(yr), y0 + 14, stroke=MUTE, sw=1)
        b += txt(X(yr), y0 + 28, str(yr), 10.5, fill=MUTE, anchor="middle")
    b += txt((X(1994) + X(2008)) / 2, y0 + 50, "시간 중심 — 체류시간·KPR", 11.5, fill=BLUE, anchor="middle", weight="700")
    b += txt((X(2008) + X(2018)) / 2, y0 + 50, "역학 축 추가", 11.5, fill="#8a5f0b", anchor="middle", weight="700")
    b += txt((X(2018) + X(2026)) / 2, y0 + 50, "구조 — 같은 질문, 정반대 답 두 번", 11.5, fill=VIOLET, anchor="middle", weight="700")

    above = [
        (1995, "연속 자극", "Valitutti 1995 · Nature",
         "pMHC 1개가 TCR을 ~200개까지 연속 자극한다. 낮은 친화도는 결함이 아니라 장치였다.", BLUE, "확립"),
        (2002, "민감도의 하한", "Irvine·Davis 2002 · Nature",
         "작용제 pMHC 1개로 Ca²⁺ 반응, ~10개로 시냅스. 모든 모델이 넘어야 할 바닥선.", BLUE, "확립"),
        (2014, "Catch bond", "Liu·Zhu 2014 · Cell",
         "작용제는 힘을 받으면 수명이 길어지고 길항제는 짧아진다. 최고 Ca²⁺는 10 pN.", AMBER, "지지"),
        (2019, "완전 TCR–CD3 구조", "Dong 2019 · Nature",
         "8량체 조립 3.7 Å. 그래도 꼬리는 비구조적이어서 triggering은 미해결.", BLUE, "확립"),
        (2025, "구조 변화가 필요하다", "Notti 2025 · Nat Commun",
         "나노디스크: 휴지는 닫힘, 결합은 열림. 형태를 잠그면 활성화가 안 된다 → 인과.", VIOLET, "최신"),
    ]
    below = [
        (1995, "Kinetic proofreading", "McKeithan 1995 · PNAS",
         "판정 기준을 친화도에서 체류시간으로 옮긴 수학적 틀. 전제는 미검증.", AMBER, "가정"),
        (2005, "디지털/아날로그 피드백", "Altan-Bonnet·Germain 2005",
         "날카로운 역치는 TCR이 아니라 하류 회로에도 있다. ERK 양성 / SHP-1 음성.", BLUE, "지지"),
        (2019, "Catch bond 반증", "Limozin 2019 · PNAS",
         "무세포 층류 챔버에서는 catch bond가 없다. 분자 고유 성질인가?", RED, "논쟁"),
        (2022, "구조 변화 부정", "Sušac 2022 · Cell",
         "계면활성제에서는 자발적 재배열 없이도 triggering이 가능해 보인다.", RED, "논쟁"),
    ]

    CW, GAP = 186, 12

    def row(items, up):
        s = ""
        n = len(items)
        total = n * CW + (n - 1) * GAP
        sx = (W - total) / 2
        for i, (yr, head, cite, body, col, tag) in enumerate(items):
            cx = sx + i * (CW + GAP)
            bb, nl = wrapw(cx + 13, 0, body, size=10.3, px=CW - 26, lh=12.8, fill=MUTE)
            ch = 76 + nl * 12.8
            cy = (y0 - 26 - ch) if up else (y0 + 72)
            dot = X(yr)
            mid = cy + ch + 13 if up else cy - 13
            s += f'<path d="M{dot} {y0 + (-9 if up else 9)} L{dot} {mid} L{cx + CW / 2} {mid} L{cx + CW / 2} {cy + (ch if up else 0)}" fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="3 3"/>\n'
            s += f'<circle cx="{dot}" cy="{y0}" r="5.5" fill="{col}" stroke="#fff" stroke-width="1.6"/>\n'
            s += box(cx, cy, CW, ch, fill="#ffffff", stroke=col, sw=1.4)
            s += txt(cx + 13, cy + 23, str(yr), 15, fill=col, weight="700")
            tb, twd = badge(cx + CW - 13 - (8 + len(tag) * 11), cy + 23, tag, col)
            s += tb
            s += txt(cx + 13, cy + 42, head, 11.8, weight="700")
            s += txt(cx + 13, cy + 57, cite, 9.6, fill=MUTE, style="italic")
            hb, _ = wrapw(cx + 13, cy + 74, body, size=10.3, px=CW - 26, lh=12.8, fill=MUTE)
            s += hb
        return s

    b += row(above, True)
    b += row(below, False)
    b += txt(28, H - 18, "색: 파랑 확립 · 노랑 가정 또는 지지 · 빨강 논쟁 · 보라 가장 최신 증거", 11, fill=MUTE)
    return doc(W, H, b, "T세포 활성화 연구의 아이디어 계보 1995-2025")


# ----------------------------------------------------------------- figure 2
def fig2_gap():
    W, H = 980, 560
    b = arrowdefs()
    b += txt(28, 34, "풀리지 않은 물리 문제 — 17~20 nm를 무엇이 건너가는가", 17, weight="700")
    b += txt(28, 56, "그리고 왜 덩치가 신호가 되는가. 높이는 nm 눈금에 비례해 그렸다.", 12.5, fill=MUTE)

    S = 5.0           # px per nm
    yT = 420          # top of the T cell membrane
    xL, xR = 150, 940

    def Y(nm):
        return yT - nm * S

    # --- T cell membrane (flat)
    b += box(xL, yT, xR - xL, 15, fill="#dfe7f2", stroke="#9fb3cd", r=2)
    b += txt(xL - 8, yT + 12, "T세포", 12, fill=MUTE, anchor="end", weight="700")

    # --- APC membrane: close contact over the TCR, bulging away on the right
    xc1, xc2, xf1 = 170, 470, 620
    p = (f"M{xc1} {Y(14)} L{xc2} {Y(14)} C{xc2 + 70} {Y(14)} {xf1 - 70} {Y(50)} "
         f"{xf1} {Y(50)} L{xR - 10} {Y(50)}")
    b += f'<path d="{p}" fill="none" stroke="#cda4a4" stroke-width="15" stroke-linecap="round"/>\n'
    b += f'<path d="{p}" fill="none" stroke="#f2e6e6" stroke-width="11" stroke-linecap="round"/>\n'
    b += txt(xc1 - 8, Y(14) + 5, "APC", 12, fill=MUTE, anchor="end", weight="700")

    # --- zone labels
    b += box(xc1, Y(58), xc2 - xc1, 22, fill="#eef3fa", stroke=BLUE, r=6)
    b += txt((xc1 + xc2) / 2, Y(58) + 16, "좁은 접촉 구역 — 간격 13~15 nm", 11.5, fill=BLUE, anchor="middle", weight="700")
    b += box(xf1, Y(58), xR - 10 - xf1, 22, fill="#f7f0fa", stroke=VIOLET, r=6)
    b += txt((xf1 + xR - 10) / 2, Y(58) + 16, "바깥 구역 — 간격 ~50 nm", 11.5, fill=VIOLET, anchor="middle", weight="700")

    # --- nm ruler
    b += line(112, yT, 112, Y(54), stroke=MUTE, sw=1)
    for nm in (0, 10, 20, 30, 40, 50):
        b += line(106, Y(nm), 118, Y(nm), stroke=MUTE, sw=1)
        b += txt(102, Y(nm) + 4, str(nm), 10.5, fill=MUTE, anchor="end")
    b += txt(112, Y(54) - 8, "nm", 10.5, fill=MUTE, anchor="middle")

    # --- TCR-CD3 + pMHC in the close zone
    xt = 330
    b += box(xt - 25, Y(14) + 7, 50, 7 * S, fill="#e8d5d5", stroke="#b98b8b", r=4)
    b += txt(xt, Y(10.4), "MHC", 10.5, anchor="middle", weight="700")
    b += box(xt - 16, Y(7) - 5, 32, 8, fill="#8e5a5a", stroke="none", r=2)
    b += txt(xt + 24, Y(7) - 8, "펩타이드", 10.5, fill="#8e5a5a", weight="700")
    b += box(xt - 25, Y(7), 50, 7 * S, fill="#d6e2f2", stroke="#7d9bc0", r=4)
    b += txt(xt, Y(3.2), "TCRαβ", 10.5, anchor="middle", weight="700")
    for dx in (-38, 38):
        b += box(xt + dx - 10, Y(2.4), 20, 2.4 * S + 15, fill="#c3d5ec", stroke="#7d9bc0", r=3)
        b += txt(xt + dx, Y(0.6), "CD3", 9, anchor="middle")
        sgn = 1 if dx > 0 else -1
        b += (f'<path d="M{xt + dx} {yT + 15} q {12 * sgn} 13 {-5 * sgn} 24 '
              f'q {-10 * sgn} 11 {7 * sgn} 20" fill="none" stroke="#7d9bc0" stroke-width="2.4"/>\n')
    b += txt(xt, yT + 72, "ITAM 세포질 꼬리", 11, fill=BLUE, anchor="middle", weight="700")
    b += txt(xt, yT + 87, "휴지 상태에선 막에 묻혀 차폐 【지지】", 10, fill=MUTE, anchor="middle")

    # --- the unexplained 17-20 nm
    gx = xt - 95
    b += arrow(gx, Y(7) - 2, gx, yT + 58, stroke=RED, sw=2, marker="aRed", both=True)
    b += box(gx - 186, (Y(7) + yT) / 2 - 2, 178, 46, fill="#fdeceb", stroke=RED, r=6)
    b += txt(gx - 176, (Y(7) + yT) / 2 + 17, "17~20 nm", 15, fill=RED, weight="700")
    b += txt(gx - 176, (Y(7) + yT) / 2 + 34, "건너는 방법 미해결 【가정】", 10.2, fill=RED)

    # --- CD45 in the far zone, excluded from the close zone
    x45 = 855
    b += box(x45 - 14, Y(50), 28, 50 * S, fill="#efe2f5", stroke=VIOLET, r=5)
    b += txt(x45, Y(50) - 8, "CD45  ~50 nm", 11.5, fill=VIOLET, anchor="middle", weight="700")
    b += txt(x45, Y(26), "탈인산화", 10, fill=VIOLET, anchor="middle")

    # ghost copy showing it cannot fit in the close zone
    xg = 500
    b += box(xg - 14, Y(50), 28, 50 * S, fill="#efe2f5", stroke=VIOLET, r=5, op=0.3)
    b += txt(xg, Y(45), "✕", 20, fill=VIOLET, anchor="middle", weight="700")
    b += arrow(xg + 22, Y(47), 636, Y(47), stroke=VIOLET, sw=1.8, marker="aAmber")
    b += box(224, Y(40) - 18, 258, 48, fill="#f7f0fa", stroke=VIOLET, r=6)
    b += txt(236, Y(40), "좁은 틈에서 밀려난다", 11.5, fill=VIOLET, weight="700")
    b += txt(236, Y(40) + 16, "= Kinetic segregation · 배제율 22~51% 【논쟁】", 9.8, fill=RED)

    # --- LFA-1 at the transition
    xlf = 680
    b += box(xlf - 12, Y(40), 24, 40 * S, fill="#e4f0e9", stroke=GREEN, r=5)
    b += txt(xlf, Y(40) - 24, "LFA-1", 11, fill=GREEN, anchor="middle", weight="700")
    b += txt(xlf, Y(40) - 11, "–ICAM-1  ~40", 9.8, fill=GREEN, anchor="middle")
    b += txt(xlf, Y(22), "~40", 10.5, fill=GREEN, anchor="middle", weight="700")
    b += txt(xlf + 20, Y(12), "12 pN 이상 걸면", 9.8, fill=GREEN)
    b += txt(xlf + 20, Y(9.4), "TCR 장력·신호 ↑", 9.8, fill=GREEN)

    b += txt(28, H - 16, "TCR–pMHC 13~15 nm, LFA-1–ICAM ~40 nm, CD45 ~50 nm. 크기 차이 자체가 신호의 일부다.", 11, fill=MUTE)
    return doc(W, H, b, "17-20 nm 신호 전달 간극과 kinetic segregation 기하")


# ----------------------------------------------------------------- figure 3
def fig3_models():
    W, H = 960, 700
    b = arrowdefs()
    b += txt(28, 34, "Triggering 모델 네 가지 — 증거와 반증", 17, weight="700")
    b += txt(28, 56, "어느 모델도 6개 요건을 모두 설명하지 못한다. 그러나 상호 배타적이지도 않다.", 12.5, fill=MUTE)

    PW, PH = 440, 290
    pos = [(30, 80), (490, 80), (30, 390), (490, 390)]

    def membranes(x, y, w):
        s = box(x + 20, y + 58, w - 40, 10, fill="#f2e6e6", stroke="#cda4a4", r=2)
        s += box(x + 20, y + 150, w - 40, 10, fill="#dfe7f2", stroke="#9fb3cd", r=2)
        return s

    # ---- panel 1: aggregation
    x, y = pos[0]
    b += box(x, y, PW, PH, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(x + 18, y + 28, "1. 응집 (aggregation)", 14.5, weight="700", fill=BLUE)
    b += txt(x + 18, y + 46, "모으면 국소 농도가 올라 반응이 추진된다", 11, fill=MUTE)
    b += membranes(x, y + 10, PW)
    for i, dx in enumerate((70, 100, 130, 215, 310)):
        col = "#7d9bc0" if i < 3 else "#cdd6e2"
        b += box(x + dx, y + 78, 18, 72, fill="#d6e2f2", stroke=col, r=3)
        if i < 3:
            b += box(x + dx, y + 68, 18, 10, fill="#8e5a5a", stroke="none", r=2)
    b += f'<path d="M{x + 60} {y + 74} q 50 -16 100 0" fill="none" stroke="{BLUE}" stroke-width="1.6" stroke-dasharray="3 3"/>\n'
    b += txt(x + 112, y + 66, "클러스터", 10.5, fill=BLUE, anchor="middle", weight="700")
    b += txt(x + 18, y + 192, "【지지】 pMHC 4량체·Ig-2량체는 신호를 켜지만 단량체는 못 켠다", 10.8, fill=BLUE)
    b += txt(x + 18, y + 208, "【지지】 TCR은 결합 전에 이미 나노클러스터로 존재", 10.8, fill=BLUE)
    b += txt(x + 18, y + 224, "【지지】 자기 pMHC가 50~100% 배경에서 공동작용제로 작동", 10.8, fill=BLUE)
    b += txt(x + 18, y + 248, "【반증】 pMHC 1개로 완전 활성화 → 클러스터링은 필요조건 아님", 10.8, fill=RED)
    b += txt(x + 18, y + 264, "【한계】 특이성·판별을 전혀 설명하지 못한다", 10.8, fill=RED)

    # ---- panel 2: conformational change
    x, y = pos[1]
    b += box(x, y, PW, PH, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(x + 18, y + 28, "2. 구조 변화 (conformational change)", 14.5, weight="700", fill=VIOLET)
    b += txt(x + 18, y + 46, "결합 정보가 알로스테릭하게 CD3 꼬리까지 전달된다", 11, fill=MUTE)
    b += membranes(x, y + 10, PW)
    b += box(x + 110, y + 78, 24, 72, fill="#d6e2f2", stroke="#7d9bc0", r=3)
    b += box(x + 110, y + 68, 24, 10, fill="#8e5a5a", stroke="none", r=2)
    b += box(x + 142, y + 100, 18, 50, fill="#efe2f5", stroke=VIOLET, r=3)
    b += f'<path d="M{x + 151} {y + 160} q 14 12 -4 18" fill="none" stroke="{VIOLET}" stroke-width="2.4"/>\n'
    b += arrow(x + 134, y + 92, x + 148, y + 104, stroke=VIOLET, sw=1.6, marker="aAmber")
    b += txt(x + 168, y + 120, "PRS 노출 → Nck", 10.5, fill=VIOLET, weight="700")
    b += txt(x + 168, y + 136, "ITAM이 막에서 떨어짐", 10.5, fill=VIOLET)
    b += txt(x + 18, y + 192, "【지지】 CD3ε 구조 변화로 PRS 노출, 형태특이항체 APA1/1이 인식", 10.8, fill=BLUE)
    b += txt(x + 18, y + 208, "【지지】 콜레스테롤 2분자가 CD3ζ를 비활성 형태로 잠근다", 10.8, fill=BLUE)
    b += txt(x + 18, y + 224, "【지지】 막관통부 아미노산 1개 치환이 전환을 막거나 촉진", 10.8, fill=BLUE)
    b += txt(x + 18, y + 248, "【논쟁】 계면활성제는 변화 없음(2022) / 나노디스크는 필요(2025)", 10.8, fill=RED)
    b += txt(x + 18, y + 264, "【한계】 왜 작용제만 그 변화를 일으키는지 설명 안 됨", 10.8, fill=RED)

    # ---- panel 3: kinetic segregation
    x, y = pos[2]
    b += box(x, y, PW, PH, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(x + 18, y + 28, "3. Kinetic segregation", 14.5, weight="700", fill=GREEN)
    b += txt(x + 18, y + 46, "덩치 큰 CD45가 좁은 틈에서 밀려나 인산화가 이긴다", 11, fill=MUTE)
    b += membranes(x, y + 10, PW)
    b += box(x + 120, y + 78, 24, 72, fill="#d6e2f2", stroke="#7d9bc0", r=3)
    b += box(x + 120, y + 68, 24, 10, fill="#8e5a5a", stroke="none", r=2)
    b += box(x + 272, y + 50, 20, 100, fill="#efe2f5", stroke=VIOLET, r=4)
    b += txt(x + 318, y + 104, "CD45", 10.5, fill=VIOLET, weight="700")
    b += txt(x + 318, y + 118, "~50 nm", 9.5, fill=MUTE)
    b += arrow(x + 252, y + 96, x + 198, y + 96, stroke=GREEN, sw=1.8, marker="aGreen", both=False)
    b += txt(x + 150, y + 170, "Lck 우세", 10.5, fill=GREEN, weight="700")
    b += txt(x + 18, y + 192, "【지지】 CD45 세포외 도메인 크기를 바꾸면 신호가 바뀐다", 10.8, fill=BLUE)
    b += txt(x + 18, y + 208, "【지지】 pMHC 쪽을 키워 틈을 넓히면 결합 그대로인데 triggering↓", 10.8, fill=BLUE)
    b += txt(x + 18, y + 224, "【지지】 미세융기 끝에서 CD45가 미리 배제돼 있어 빠른 판정 가능", 10.8, fill=BLUE)
    b += txt(x + 18, y + 248, "【논쟁】 실제 배제율은 22%·51%, 세포 내 평균 ~37% 부분 배제뿐", 10.8, fill=RED)
    b += txt(x + 18, y + 264, "【논쟁】 CD3ζ+Lck 클러스터링만으로 고농도 CD45를 이긴다", 10.8, fill=RED)

    # ---- panel 4: mechanosensor
    x, y = pos[3]
    b += box(x, y, PW, PH, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(x + 18, y + 28, "4. 역학 감지 (mechanosensor)", 14.5, weight="700", fill=AMBER)
    b += txt(x + 18, y + 46, "pN 단위 당기는 힘이 triggering을 일으키거나 증폭한다", 11, fill=MUTE)
    b += membranes(x, y + 10, PW)
    b += box(x + 150, y + 78, 24, 72, fill="#d6e2f2", stroke="#7d9bc0", r=3)
    b += box(x + 150, y + 68, 24, 10, fill="#8e5a5a", stroke="none", r=2)
    b += arrow(x + 118, y + 84, x + 118, y + 148, stroke=AMBER, sw=2.4, marker="aAmber")
    b += txt(x + 110, y + 104, "10~20 pN", 11.5, fill=AMBER, weight="700", anchor="end")
    b += txt(x + 110, y + 119, "액틴 / 미오신 II", 9.8, fill=MUTE, anchor="end")
    b += txt(x + 110, y + 133, "가 당긴다", 9.8, fill=MUTE, anchor="end")
    b += f'<path d="M{x + 240} {y + 96} q 30 -26 60 0 q 30 26 60 0" fill="none" stroke={chr(34)}{AMBER}{chr(34)} stroke-width="2"/>\n'
    b += txt(x + 300, y + 74, "catch bond", 10.5, fill=AMBER, anchor="middle", weight="700")
    b += txt(x + 18, y + 192, "【지지】 단일 결합에 가한 pN 힘이 Ca²⁺ 신호를 켠다", 10.8, fill=BLUE)
    b += txt(x + 18, y + 208, "【지지】 66쌍의 힘–수명 곡선. αβ는 catch, γδ는 아님 (기능과 대응)", 10.8, fill=BLUE)
    b += txt(x + 18, y + 224, "【지지】 Cβ–CD3 접촉 잔기 돌연변이가 IL-2와 상관되게 catch 조절", 10.8, fill=BLUE)
    b += txt(x + 18, y + 248, "【논쟁】 무세포계에서는 catch bond가 보이지 않는다 (그림 4)", 10.8, fill=RED)
    b += txt(x + 18, y + 264, "【가정】 힘이 CD3 꼬리까지 전달되는 경로 자체가 불명", 10.8, fill=AMBER)

    return doc(W, H, b, "TCR triggering 네 모델의 증거와 반증")


# ----------------------------------------------------------------- figure 4
def fig4_catchslip():
    W, H = 940, 560
    b = arrowdefs()
    b += txt(28, 34, "Catch bond 논쟁 — 왜 같은 분자쌍에서 정반대 결과가 나오나", 17, weight="700")
    b += txt(28, 56, "모식도이며 실측 수치가 아니다. 축의 규모와 측정점 분포만 문헌을 따랐다.", 12.5, fill=MUTE)

    # axes
    ox, oy = 132, 428
    pw, ph = 452, 296
    b += line(ox, oy, ox + pw, oy, stroke=INK, sw=1.6)
    b += line(ox, oy, ox, oy - ph, stroke=INK, sw=1.6)
    b += txt(ox + pw / 2, oy + 44, "결합에 가한 힘  (pN)", 12.5, anchor="middle", weight="700")
    b += f'<text x="{ox - 56}" y="{oy - ph / 2}" font-size="12.5" font-weight="700" text-anchor="middle" transform="rotate(-90 {ox - 56} {oy - ph / 2})">단일 결합 수명 (s)</text>\n'
    fmax = 30.0

    def X(f):
        return ox + f / fmax * pw

    def Y(t):
        return oy - min(t, 10.0) / 10.0 * ph

    for f in range(0, 31, 5):
        b += line(X(f), oy, X(f), oy + 5, stroke=MUTE, sw=1)
        b += txt(X(f), oy + 20, str(f), 11, fill=MUTE, anchor="middle")
    for t in (0, 2, 4, 6, 8, 10):
        b += line(ox - 5, Y(t), ox, Y(t), stroke=MUTE, sw=1)
        b += txt(ox - 10, Y(t) + 4, str(t), 11, fill=MUTE, anchor="end")
        if t:
            b += line(ox, Y(t), ox + pw, Y(t), stroke=LINE, sw=0.7, dash="2 4")

    def poly(fn, col, sw=2.6, dash=None):
        pts = " ".join(f"{X(f):.1f},{Y(fn(f)):.1f}" for f in [i * 0.25 for i in range(1, int(fmax * 4) + 1)])
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<polyline points="{pts}" fill="none" stroke="{col}" '
                f'stroke-width="{sw}" stroke-linejoin="round"{d}/>\n')

    # catch-slip: rises to peak near 11 pN then decays
    catch = lambda f: 0.9 + 6.4 * math.exp(-((f - 11.0) ** 2) / 58.0) * (1 - math.exp(-f / 2.2))
    # slip only: monotonic decay
    slip = lambda f: 2.6 * math.exp(-f / 7.0) + 0.12
    b += poly(catch, BLUE)
    b += poly(slip, RED)
    b += txt(X(13.5), Y(7.6), "작용제 — catch-slip", 12, fill=BLUE, weight="700")
    b += txt(X(13.5), Y(7.6) + 15, "힘을 받으면 수명이 길어진다", 10.5, fill=BLUE)
    b += txt(X(6.0), Y(1.0) + 22, "길항제 — slip only", 12, fill=RED, weight="700")

    # the ~10 pN Ca2+ optimum
    b += line(X(10), oy, X(10), oy - ph, stroke=AMBER, sw=1.6, dash="5 4")
    b += txt(X(10) + 6, oy - ph + 14, "최고 Ca²⁺ 반응 ≈ 10 pN", 11, fill=AMBER, weight="700")
    b += txt(X(10) + 6, oy - ph + 29, "장력 탐침 측정 10~20 pN과 겹침", 10.2, fill=MUTE)

    # where the dissenting studies sampled
    b += box(ox + 1, oy - ph, X(10) - ox - 1, ph, fill=RED, stroke="none", r=0, op=0.06)
    for f, t in ((6.5, 2.9), (9.0, 2.2)):
        b += f'<circle cx="{X(f)}" cy="{Y(t)}" r="5" fill="none" stroke="{RED}" stroke-width="2"/>\n'
    for f in (12.0, 16.0, 20.0, 24.0, 28.0):
        b += f'<circle cx="{X(f)}" cy="{Y(slip(f) + 0.3)}" r="5" fill="none" stroke="{RED}" stroke-width="2"/>\n'
    b += poly(lambda f: slip(f) + 0.3, RED, sw=1.4, dash="6 4")
    b += txt(X(1.2), Y(8.35), "10 pN 이하 측정점 ≤ 2개", 11, fill=RED, weight="700")
    b += txt(X(1.2), Y(8.35) + 16, "→ 저력 점이 이상치로 보인다", 10.2, fill=RED)

    # right-hand explanation column
    cx = 640
    b += box(cx, 92, 272, 360, fill=PANEL, stroke=LINE, r=10)
    b += txt(cx + 16, 118, "불일치의 원인은 대부분 기법", 13, weight="700")
    rows = [
        (BLUE, "catch bond 관찰", "BFP·광집게, 세포 표면 TCR, force-clamp. 66쌍 보고"),
        (RED, "관찰 안 됨", "층류 챔버, 무세포·비당화 세포외 도메인, Bell 식 적합"),
        (MUTE, "결정적 정황", "동일 쌍(1G4–NY-ESO-1:HLA-A2)이 BFP에서는 catch bond"),
        (MUTE, "왜 세포가 필요한가", "비당화 도메인은 수명 억제. Cβ–CD3 cis 조절이 사라짐"),
        (AMBER, "힘 이력 의존", "force-clamp는 catch, force-ramp는 slip으로 나타난다"),
    ]
    yy = 142
    for col, head, body in rows:
        b += f'<circle cx="{cx + 22}" cy="{yy + 1}" r="4.5" fill="{col}"/>\n'
        b += txt(cx + 34, yy + 5, head, 11.5, weight="700", fill=col if col != MUTE else INK)
        wb, n = wrapw(cx + 34, yy + 21, body, size=10.2, px=224, lh=12.6, fill=MUTE)
        b += wb
        yy += 21 + n * 12.6 + 9
    b += txt(cx + 16, 440, "세포가 가하는 힘의 파형은 아직 모른다 【가정】", 10.5, fill="#8a5f0b", weight="700")

    b += txt(28, H - 18, "빨간 원 = 반증 측 연구의 전형적 측정점 분포. 음영 = catch bond가 나타나는 구간.", 11, fill=MUTE)
    return doc(W, H, b, "Catch bond 대 slip bond 및 측정 기법 논쟁")


# ----------------------------------------------------------------- figure 5
def fig5_kpr():
    W, H = 980, 450
    b = arrowdefs()
    b += txt(28, 34, "Kinetic proofreading — 전제와, 그 전제를 흔드는 관찰", 17, weight="700")
    b += txt(28, 56, "KPR은 ‘얼마나 오래 붙어 있나’를 판정 기준으로 만들었다. 세 전제는 모두 아직 가정이다.", 12.5, fill=MUTE)

    # chain
    y = 140
    xs = [90, 230, 370, 510, 650]
    names = ["결합", "Lck·공동수용체", "ZAP-70 활성화", "LAT 신호체", "비가역 — 인식"]
    for i, (x, n) in enumerate(zip(xs, names)):
        col = GREEN if i == len(xs) - 1 else BLUE
        b += box(x - 58, y - 24, 116, 48, fill="#ffffff", stroke=col, sw=1.6, r=8)
        wb, _ = wrap(x, y + 4, n, size=11, width=14, lh=13, anchor="middle", weight="700")
        b += wb
        if i < len(xs) - 1:
            b += arrow(x + 60, y, xs[i + 1] - 62, y, stroke=BLUE, sw=1.8, marker="aBlue")
        # dissociation arrow
        b += arrow(x, y + 26, x, y + 66, stroke=RED, sw=1.6, marker="aRed")
        b += txt(x, y + 82, "해리", 10, fill=RED, anchor="middle")
    b += txt(xs[0] - 58, y - 38, "k_off 가 느려야 사슬이 끝까지 간다", 11, fill=MUTE)
    b += box(xs[-1] + 72, y - 24, 150, 48, fill="#e4f0e9", stroke=GREEN, r=8)
    b += txt(xs[-1] + 84, y - 4, "최소 체류시간 역치", 11, fill=GREEN, weight="700")
    b += txt(xs[-1] + 84, y + 13, "수 초 규모 【지지】", 10.2, fill=MUTE)

    b += box(60, y + 100, 390, 42, fill="#fdf3e6", stroke=AMBER, r=8)
    b += txt(74, y + 119, "【가정】 조기 해리는 사슬을 완전히 초기화한다", 11.5, fill="#8a5f0b", weight="700")
    b += txt(74, y + 135, "직접 검증된 적이 없는, KPR의 핵심 전제", 10.2, fill=MUTE)

    # the three failures
    yy = 330
    b += txt(28, yy - 12, "KPR이 설명하지 못하는 것", 13.5, weight="700", fill=RED)
    fails = [
        ("지속 결합이 필요하지 않다",
         "단일 결합 수명과 Ca²⁺를 동시에 재면, 역치를 넘는 연속 결합 없이도 신호가 켜진다. 간헐적 결합의 수명이 누적되는 쪽 — 1995년 연속 자극과 합치한다."),
        ("tonic 신호",
         "자기 항원과의 약한 지속 상호작용은 생존·항상성에 필수인데, 시간 역치 모델에서는 설명되지 않는다."),
        ("off-rate는 평균값",
         "개별 결합 수명은 매우 확률적이고 분포가 크게 겹친다. pMHC 1개로 판정이 가능하다면 이 잡음을 어떻게 뚫는가."),
    ]
    for i, (head, body) in enumerate(fails):
        x = 30 + i * 310
        b += box(x, yy, 292, 92, fill="#ffffff", stroke=RED, sw=1.2, r=8)
        b += txt(x + 14, yy + 22, f"{i + 1}. {head}", 11.5, weight="700", fill=RED)
        wb, _ = wrapw(x + 14, yy + 42, body, size=9.8, px=264, lh=12.6, fill=MUTE)
        b += wb
    return doc(W, H, b, "Kinetic proofreading의 전제와 반례")


# ----------------------------------------------------------------- figure 6
def fig6_structure():
    W, H = 920, 420
    b = arrowdefs()
    b += txt(28, 34, "같은 기법, 다른 막 환경 — 2022 대 2025", 17, weight="700")
    b += txt(28, 56, "저온전자현미경으로 둘 다 TCR–CD3를 봤는데, 결론이 반대다. 2025년이 인과 실험을 추가했다.", 12.5, fill=MUTE)

    def panel(x, title, sub, col, resting, bound, concl, causal, tag):
        s = box(x, 86, 410, 300, fill="#ffffff", stroke=col, sw=1.6, r=10)
        tb, tw = badge(x + 410 - 16 - (8 + len(tag) * 11), 112, tag, col)
        s += tb
        s += txt(x + 18, 112, title, 14.5, weight="700", fill=col)
        s += txt(x + 18, 131, sub, 11, fill=MUTE)
        # two mini cartoons
        for k, (lab, shape) in enumerate([("비결합 (휴지)", resting), ("pMHC 결합", bound)]):
            cx = x + 80 + k * 190
            s += box(cx - 56, 152, 112, 20, fill="#eef1f6", stroke=LINE, r=3)
            s += txt(cx, 166, lab, 10.5, anchor="middle", weight="700")
            # membrane
            s += box(cx - 56, 238, 112, 12, fill="#dfe7f2", stroke="#9fb3cd", r=2)
            if k == 1:
                s += box(cx - 34, 168, 68, 13, fill="#e8d5d5", stroke="#b98b8b", r=3)
                s += box(cx - 18, 171, 36, 6, fill="#8e5a5a", stroke="none", r=2)
                s += txt(cx + 42, 179, "pMHC", 9.5, fill="#8e5a5a", weight="700")
            if shape == "open":
                s += box(cx - 30, 186, 20, 52, fill="#d6e2f2", stroke="#7d9bc0", r=3)
                s += box(cx + 10, 186, 20, 52, fill="#d6e2f2", stroke="#7d9bc0", r=3)
                s += txt(cx, 268, "열림 · 확장", 10.5, anchor="middle", fill="#2f6fb5", weight="700")
            else:
                s += box(cx - 19, 200, 18, 38, fill="#d6e2f2", stroke="#7d9bc0", r=3)
                s += box(cx + 1, 200, 18, 38, fill="#d6e2f2", stroke="#7d9bc0", r=3)
                s += txt(cx, 268, "닫힘 · 압축", 10.5, anchor="middle", fill=VIOLET, weight="700")
        s += arrow(x + 148, 212, x + 190, 212, stroke=MUTE, sw=1.6, marker="aMute")
        for j, l in enumerate(concl.split("\n")):
            s += txt(x + 18, 300 + j * 15, l, 11, fill=INK if j == 0 else MUTE,
                     weight="700" if j == 0 else "400")
        for j, l in enumerate(causal.split("\n")):
            s += txt(x + 18, 346 + j * 15, l, 10.5, fill=col)
        return s

    b += panel(30, "Sušac 2022 · Cell", "계면활성제(digitonin), 3.08 Å, 11 subunit", RED,
               "open", "open",
               "자발적 구조 재배열 없이도 triggering 가능\n휴지 상태가 이미 열려 있으니 결합이 바꿀 것이 없다",
               "인과 실험 없음 — 구조 비교만", "논쟁")
    b += panel(480, "Notti 2025 · Nat Commun", "나노디스크(막 재구성), 생리적 휴지 상태", VIOLET,
               "closed", "open",
               "휴지 = 닫힌·압축 두 형태, HLA 결합 = 열린·확장\n계면활성제의 ‘열린 휴지 상태’는 인공물이라는 해석",
               "형태 고정 이황화 돌연변이 → 최대 활성화 안 됨\n= 상관이 아니라 필요조건의 인과 증거", "최신")

    b += txt(28, H - 16, "측정 환경(계면활성제 대 지질막)이 결론을 바꾼 가장 선명한 사례. 분야는 아직 이 문제를 미결로 다룬다.", 11, fill=MUTE)
    return doc(W, H, b, "Susac 2022 대 Notti 2025 구조 결론 충돌")


# ----------------------------------------------------------------- figure 7
def fig7_implication():
    W, H = 1000, 440
    b = arrowdefs()
    b += txt(28, 34, "우리 프로젝트(TAP Challenge)로 옮기면", 17, weight="700")
    b += txt(28, 56, "활성화에 관련된 구조 정보는 ‘한 형태’가 아니라 ‘형태 사이의 차이’에 있다.", 12.5, fill=MUTE)

    # left: what the task asks vs what we can compute
    b += box(30, 84, 270, 150, fill=PANEL, stroke=LINE, r=10)
    b += txt(46, 110, "대회가 요구하는 것", 13, weight="700")
    b += txt(46, 134, "서열 4개 → 활성화 성향 0~1", 11, fill=MUTE)
    b += box(46, 148, 238, 34, fill="#ffffff", stroke=LINE, r=6)
    b += txt(56, 169, "TCRα · TCRβ · 펩타이드 · HLA", 11, fill=INK)
    b += txt(46, 204, "채점: AUROC", 11, fill=MUTE)
    b += txt(46, 222, "활성화 = 결합 + 역학 + 하류 회로", 11, fill=RED, weight="700")

    b += box(30, 254, 270, 150, fill="#fdeceb", stroke=RED, r=10)
    b += txt(46, 280, "우리 데이터가 담은 것", 13, weight="700", fill=RED)
    b += txt(46, 302, "VDJdb 기반 벤치마크, 공개 모델 전부", 11, fill=MUTE)
    b += txt(46, 320, "NetTCR-2.2 · ERGO-II · TULIP ·", 10.5, fill=MUTE)
    b += txt(46, 336, "TCRen · enFoldX", 10.5, fill=MUTE)
    b += txt(46, 362, "= 결합 / 특이성의 대리지표", 11.5, fill=RED, weight="700")
    b += txt(46, 380, "방법의 결함이 아니라 공개 데이터의 성질", 10.2, fill=MUTE)

    # middle: single structure vs ensemble
    b += arrow(306, 244, 348, 244, stroke=MUTE, sw=1.8, marker="aMute")
    b += box(356, 84, 300, 320, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(372, 110, "구조로 무엇이 보이나", 13, weight="700")

    # energy landscapes
    def landscape(x, y, w, h, kind, col):
        n = 60
        pts = []
        for i in range(n + 1):
            t = i / n
            if kind == "sharp":
                v = math.exp(-((t - 0.5) ** 2) / 0.006)
            else:
                v = (math.exp(-((t - 0.3) ** 2) / 0.012)
                     + 0.9 * math.exp(-((t - 0.7) ** 2) / 0.016))
            pts.append(f"{x + t * w:.1f},{y + h - v / 1.9 * h:.1f}")
        s = f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.2"/>\n'
        s += line(x, y + h, x + w, y + h, stroke=LINE, sw=1)
        return s

    b += box(372, 126, 124, 108, fill=PANEL, stroke=LINE, r=8)
    b += txt(434, 146, "구조 1개", 11.5, anchor="middle", weight="700")
    b += landscape(384, 154, 100, 60, "sharp", MUTE)
    b += txt(434, 228, "한 우물만 보인다", 10, fill=MUTE, anchor="middle")

    b += box(516, 126, 124, 108, fill="#eef3fa", stroke=BLUE, r=8)
    b += txt(578, 146, "앙상블", 11.5, anchor="middle", weight="700", fill=BLUE)
    b += landscape(528, 154, 100, 60, "rough", BLUE)
    b += txt(578, 228, "지형의 평탄함이 보인다", 10, fill=BLUE, anchor="middle")

    b += txt(372, 262, "catch bond의 유력한 기작은", 11, fill=MUTE)
    b += txt(372, 278, "“힘이 에너지 지형의 모양을 바꾼다”", 11.5, weight="700")
    b += txt(372, 300, "앙상블 표준편차 = 한 형태로 고정되나,", 11, fill=MUTE)
    b += txt(372, 316, "여러 형태 사이에서 흔들리나", 11, fill=MUTE)
    b += box(372, 324, 268, 74, fill="#e4f0e9", stroke=GREEN, r=8)
    b += txt(386, 344, "직접 재봤다 — 1개 0.492 → 앙상블 0.540", 10.8, fill=GREEN, weight="700")
    b += txt(386, 362, "순서는 가설대로. 단 95% 구간 0.476~0.600,", 9.8, fill=MUTE)
    b += txt(386, 378, "아직 무작위와 구별되지 않는다 (복합체 741개)", 9.8, fill=MUTE)

    # right: ceiling
    b += arrow(664, 244, 700, 244, stroke=MUTE, sw=1.8, marker="aMute")
    b += box(708, 84, 262, 320, fill="#fdf3e6", stroke=AMBER, sw=1.4, r=10)
    b += txt(724, 110, "그래도 상한은 낮다", 13, weight="700", fill="#8a5f0b")
    lim = [
        "판별의 상당 부분이 TCR 분자 밖에 있다",
        "하류 피드백 (ERK / SHP-1)",
        "공동수용체 협동, 공동자극·억제",
        "세포 상태 의존성, 분자 기억",
        "catch bond가 고유 성질인지도 미결",
        "무세포계에서 사라진다 = 서열·구조로 접근 못 하는 성분이 있다",
    ]
    yy = 136
    for i, l in enumerate(lim):
        col = INK if i == 0 else MUTE
        wgt = "700" if i in (0,) else "400"
        if i:
            b += f'<circle cx="{728}" cy="{yy - 4}" r="3" fill="{AMBER}"/>\n'
        wb, n = wrapw(740 if i else 724, yy, l, size=10.6,
                      px=(214 if i else 230), lh=13.4, fill=col, weight=wgt)
        b += wb
        yy += n * 13.4 + 11
    b += box(724, 330, 230, 58, fill="#ffffff", stroke=AMBER, r=8)
    b += txt(736, 352, "IMMREP25 최고 성적", 11, weight="700")
    b += txt(736, 370, "macro-AUC₀.₁ 0.60", 12, fill="#8a5f0b", weight="700")

    return doc(W, H, b, "T세포 활성화 메커니즘이 TAP Challenge 모델링에 주는 함의")



# ------------------------------------------------------- figure: benchmark
def fig8_bench():
    W, H = 1040, 556
    b = arrowdefs()
    b += txt(28, 34, "우리가 만든 시험지 — 음성은 만들어야 하고, 시험 문제는 숨겨야 한다", 17, weight="700")
    b += txt(28, 56, "공개 데이터에는 '반응한 쌍'만 있다. 반응하지 않은 쌍은 직접 만들어야 한다.", 12.5, fill=MUTE)

    # panel 1 - positives and negatives
    b += box(28, 84, 470, 440, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(46, 112, "① 음성을 만드는 두 가지 방법", 13.5, weight="700")

    def pair(x, y, plate, food, tcr, pc, ok):
        g = box(x, y, 184, 86, fill=PANEL, stroke=LINE, r=8)
        g += box(x + 14, y + 44, 100, 12, fill=pc, stroke=LINE, r=3)
        g += txt(x + 64, y + 72, plate, 9.5, fill=MUTE, anchor="middle")
        g += box(x + 44, y + 30, 40, 12, fill="#f3d9a4", stroke="#c98a16", r=3)
        g += txt(x + 64, y + 26, food, 9.5, anchor="middle")
        g += box(x + 128, y + 24, 40, 34, fill="#e4ecf7", stroke=BLUE, r=5)
        g += txt(x + 148, y + 45, tcr, 10, anchor="middle", fill=BLUE)
        g += txt(x + 174, y + 16, "✓" if ok else "✗", 15,
                 anchor="middle", fill=GREEN if ok else RED, weight="700")
        return g

    b += txt(46, 140, "양성 — 실험에서 반응이 확인된 쌍", 11.5, fill=GREEN, weight="700")
    b += pair(46, 148, "HLA-A", "펩티드 A", "TCR 1", "#f6d6d9", True)

    b += txt(46, 268, "어려운 음성 — 접시는 같고 음식만 다르다", 11.5, fill=INK, weight="700")
    b += pair(46, 276, "HLA-A", "펩티드 B", "TCR 1", "#f6d6d9", False)
    b += txt(242, 316, "TCR을 봐야만", 10.5, fill=INK)
    b += txt(242, 332, "구별할 수 있다", 10.5, fill=INK, weight="700")

    b += txt(46, 396, "쉬운 음성 — 접시부터 다르다", 11.5, fill=RED, weight="700")
    b += pair(46, 404, "HLA-B", "펩티드 C", "TCR 1", "#d9e6f6", False)
    b += txt(242, 444, "TCR을 안 봐도", 10.5, fill=RED)
    b += txt(242, 460, "맞힐 수 있다 = 우회로", 10.5, fill=RED, weight="700")
    b += txt(46, 500, "그래서 두 종류를 나눠서 따로 채점한다.", 11, fill=MUTE)

    # panel 2 - split
    b += box(528, 84, 484, 440, fill="#ffffff", stroke=LINE, sw=1.4, r=10)
    b += txt(546, 112, "② 시험 문제를 진짜로 숨기기", 13.5, weight="700")
    b += txt(546, 140, "테스트에 쓸 펩티드 14종은, 학습에 쓴 183종 어느 것과도", 11, fill=MUTE)
    b += txt(546, 158, "글자 4개 이상 다르다. 비슷한 걸 외워서 맞힐 수가 없다.", 11, fill=MUTE)

    ax0, ax1, ay = 566, 968, 256
    b += line(ax0, ay, ax1, ay, stroke=INK, sw=1.5)
    for i in range(0, 7):
        xx = ax0 + i / 6 * (ax1 - ax0)
        b += line(xx, ay, xx, ay + 7, stroke=MUTE, sw=1)
        b += txt(xx, ay + 24, str(i), 10.5, fill=MUTE, anchor="middle")
    b += txt(ax0, ay + 48, "학습 펩티드와 몇 글자나 다른가", 11, fill=MUTE)

    for i, f in enumerate((0.0, 0.02, 0.05)):
        xx = ax0 + f * (ax1 - ax0)
        b += f'<circle cx="{xx:.0f}" cy="{ay - 16}" r="7" fill="{MUTE}" opacity="0.5"/>\n'
    b += txt(ax0 + 6, ay - 34, "학습에 쓴 183종", 11, fill=MUTE, weight="700")

    for f in (4, 5, 6, 7):
        xx = ax0 + min(f, 6) / 6 * (ax1 - ax0)
        b += f'<circle cx="{xx:.0f}" cy="{ay - 16}" r="7" fill="{GREEN}"/>\n'
    b += txt(ax0 + 4.0 / 6 * (ax1 - ax0), ay - 34, "테스트 14종", 11,
             fill=GREEN, weight="700", anchor="middle")

    b += box(546, 330, 448, 80, fill="#fdeceb", stroke=RED, r=8)
    b += txt(564, 356, "이것을 안 하면 무슨 일이 생기나", 12, weight="700", fill=RED)
    b += txt(564, 380, "공개된 모델들은 이 거리를 재지 않았다. 재어 보니 우리 테스트", 10.8, fill=INK)
    b += txt(564, 398, "14종 중 13종이 그들의 학습 펩티드와 1글자 이내였다.", 10.8, fill=INK)

    b += txt(546, 444, "채점도 세 개를 같이 본다", 12, weight="700")
    b += txt(546, 468, "① 처음 보는 펩티드 점수   ② 상위권만 골라내는 점수", 10.8, fill=MUTE)
    b += txt(546, 488, "③ 우회로를 얼마나 썼나 (쉬운 음성 − 어려운 음성)", 10.8, fill=MUTE)

    return doc(W, H, b, "벤치마크 설계 — 음성 설계와 unseen 분할")


# --------------------------------------------------------- figure: results
def fig9_results():
    W, H = 1040, 600
    b = arrowdefs()
    b += txt(28, 34, "28번 돌려서 나온 것 — 전부 0.5 근처에 모인다", 17, weight="700")
    b += txt(28, 56, "누수가 없는 결과만. 처음 보는 펩티드에서의 점수(1.0이 완벽, 0.50이 찍기).", 12.5, fill=MUTE)

    x0, x1 = 352, 862
    lo, hi = 0.43, 0.68
    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    rows = [
        ("서열 학습 · 어려운 음성만 (M9)", 0.573, 0.073, MUTE),
        ("서열 학습 · 표준 (M2)", 0.563, 0.054, MUTE),
        ("접촉 포텐셜 · 학습 없음 (M12b)", 0.544, 0.071, GREEN),
        ("구조 앙상블 (M13c)", 0.540, 0.160, GREEN),
        ("NetTCR-2.2 · 정직하게 재학습", 0.527, 0.046, MUTE),
        ("ERGO-II · 정직하게 재학습", 0.495, 0.041, MUTE),
        ("서열 검색 · 학습 없음 (M6)", 0.448, 0.037, RED),
    ]

    ytop, pitch, bh = 112, 48, 22
    b += txt(946, ytop - 40, "상위권 판별", 11, fill=MUTE, anchor="middle")

    for i, (lab, v, a01, col) in enumerate(rows):
        y = ytop + i * pitch
        b += txt(336, y + 16, lab, 11.5, anchor="end",
                 weight="700" if col == GREEN else "400")
        x = X(v)
        if v >= 0.50:
            b += box(X(0.50), y, x - X(0.50), bh, fill=col, stroke=col, r=3, op=0.85)
            b += txt(x + 8, y + 16, f"{v:.3f}", 11.5, fill=col, weight="700")
        else:
            b += box(x, y, X(0.50) - x, bh, fill=col, stroke=col, r=3, op=0.85)
            b += txt(x - 8, y + 16, f"{v:.3f}", 11.5, fill=col, weight="700", anchor="end")
        b += txt(946, y + 16, f"{a01:.3f}", 11.5, anchor="middle",
                 fill=GREEN if a01 > 0.1 else MUTE, weight="700" if a01 > 0.1 else "400")

    ybot = ytop + len(rows) * pitch
    b += line(X(0.50), ytop - 8, X(0.50), ybot - 14, stroke=INK, sw=1.6)
    b += txt(X(0.50), ytop - 18, "0.50 = 찍기", 11, anchor="middle", weight="700")
    b += line(X(0.66), ytop - 8, X(0.66), ybot - 14, stroke=GREEN, sw=1.4, dash="5 4")
    b += txt(X(0.66), ytop - 18, "0.66 = 공개 보고 최고", 11, anchor="end",
             fill=GREEN, weight="700")

    b += box(28, ybot + 16, 470, 118, fill=PANEL, stroke=LINE, r=9)
    b += txt(46, ybot + 44, "같은 모델이 아는 펩티드에서는", 12, weight="700")
    b += txt(46, ybot + 72, "0.94", 30, fill=RED, weight="700")
    b += txt(126, ybot + 72, "를 낸다.", 13, fill=MUTE)
    b += txt(46, ybot + 102, "학습이 안 된 게 아니라, 외운 것을 쓸 수 없는 것이다.", 11, fill=INK)

    b += box(522, ybot + 16, 490, 118, fill="#e4f0e9", stroke=GREEN, r=9)
    b += txt(540, ybot + 44, "하나만 다르다 — 구조 앙상블의 ‘상위권 판별’", 12,
             weight="700", fill=GREEN)
    b += txt(540, ybot + 70, "0.160 — 다른 모든 모델이 0.073 이하다. 전체 순위는 못", 11, fill=INK)
    b += txt(540, ybot + 88, "매겨도 반응하는 쌍 몇 개는 위로 올린다는 뜻이고,", 11, fill=INK)
    b += txt(540, ybot + 106, "대회가 요구하는 능력에 더 가깝다.", 11, fill=INK, weight="700")

    return doc(W, H, b, "모델 28건의 결과 요약")


FIGS = [
    ("fig0_core.svg", fig0_core),
    ("fig_mech.svg", fig_mech),
    ("fig1_timeline.svg", fig1_timeline),
    ("fig2_gap.svg", fig2_gap),
    ("fig3_models.svg", fig3_models),
    ("fig4_catchslip.svg", fig4_catchslip),
    ("fig5_kpr.svg", fig5_kpr),
    ("fig6_structure.svg", fig6_structure),
    ("fig7_implication.svg", fig7_implication),
    ("fig8_bench.svg", fig8_bench),
    ("fig9_results.svg", fig9_results),
]

if __name__ == "__main__":
    for name, fn in FIGS:
        p = os.path.join(OUT, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(fn())
        print(f"{name:26s} {os.path.getsize(p):7d} B")
