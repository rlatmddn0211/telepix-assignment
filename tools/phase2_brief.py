"""Create the Korean CP2 review PDF from the published MuJoCo evidence (system Python)."""

import json
import sys
from pathlib import Path

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo

ROOT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1] / "results/phase2/cp2"
)
W, H = 1200, 800
ink, muted, green, orange, gray, light = "113049", "52687B", "00695C", "B6451D", "D2DFE5", "EEF6F5"
data = json.loads((ROOT / "comparison.json").read_text())["runs"]
scores = json.loads((ROOT / "ranking.json").read_text())["parts"]
audit = json.loads((ROOT / "contact_audit.json").read_text())["runs"]
solar = data["solar_pcb"]
pin = data["inhibit_pin"]
if (solar["success"], pin["success"]) != (10, 9) or audit["solar_pcb"]["successes_both_faces"] != 10:
    raise ValueError("Recorded findings have changed. Review the interpretation before publishing.")
pdf = cairo.PDFSurface(str(ROOT / "OreSat-CP2-ko.pdf"), W, H)
pdf.set_metadata(cairo.PDF_METADATA_TITLE, "TelePIX | Phase 2 CP2 · OreSat 조립 작업 선정")
c = cairo.Context(pdf)


def color(rgb):
    c.set_source_rgb(*(x / 255 for x in bytes.fromhex(rgb)))


def rect(x, y, w, h, shade):
    color(shade)
    c.rectangle(x, y, w, h)
    c.fill()


def txt(x, y, s, size=18, weight=False, col=ink, align=0, limit=0, url=None):
    layout = PangoCairo.create_layout(c)
    font = Pango.FontDescription("Noto Sans CJK KR")
    font.set_absolute_size(size * Pango.SCALE)
    if weight:
        font.set_weight(Pango.Weight.BOLD)
    layout.set_font_description(font)
    layout.set_text(str(s), -1)
    width, height = layout.get_pixel_size()
    if limit and width > limit or x + width * (1 - align) > W - 10:
        raise ValueError((s, width, limit))
    if url:
        c.tag_begin(cairo.TAG_LINK, "uri='" + url + "'")
    c.move_to(x - width * align, y - height / 2)
    color(col)
    PangoCairo.show_layout(c, layout)
    if url:
        c.tag_end(cairo.TAG_LINK)


def img(path, x, y, w, h, clip=False):
    src = cairo.ImageSurface.create_from_png(str(ROOT / path))
    sw, sh = src.get_width(), src.get_height()
    if clip:
        sw, sh = 956, 632
    scale = min(w / sw, h / sh)
    c.save()
    c.translate(x + (w - sw * scale) / 2, y + (h - sh * scale) / 2)
    c.scale(scale, scale)
    c.rectangle(0, 0, sw, sh)
    c.clip()
    c.set_source_surface(src, 0, -72 if clip else 0)
    c.paint()
    c.restore()


def start(num, topic, title, sub):
    rect(0, 0, W, H, "FFFFFF")
    rect(42, 31, 10, 14, green)
    txt(64, 38, "TELEPIX    /    PHASE 2    +    CP2", 15, True, green)
    txt(1158, 38, topic, 16, True, muted, 1)
    rect(42, 61, 1116, 1, gray)
    txt(42, 101, title, 33, True, limit=1116)
    txt(43, 147, sub, 18, False, muted, limit=1116)
    rect(42, 743, 1116, 1, gray)
    txt(
        42,
        768,
        "A0912    ×    Robotiq 2F-85     /     MuJoCo 3.3.0     /     2026.12.18",
        14,
        False,
        muted,
    )
    txt(1158, 768, f"{num:02d}     /     06", 15, True, green, 1)


def row(y, fields, cols, head=False, h=38, mark=None):
    if head:
        rect(cols[0] - 10, y - h / 2, cols[-1] - cols[0] + 20, h, light)
    else:
        rect(cols[0] - 10, y + h / 2, cols[-1] - cols[0] + 20, 1, gray)
    for i, (s, x, end) in enumerate(zip(fields, cols, cols[1:])):
        txt(
            x,
            y,
            s,
            16 if head else 17,
            head or i == 0,
            green if head else mark or ink,
            limit=end - x - 6,
        )


def note(x, y, title, lines, shade=green):
    txt(x, y, title, 21, True, shade)
    for i, line in enumerate(lines):
        txt(x, y + 36 + 28 * i, line, 17, False, ink)


start(
    1,
    "01   /   작업 선정",
    "1순위는 태양광 기판 한 장을 Y 프레임에 맞춰 놓는 작업이다",
    "한 팔로 기판을 집고 여덟 구멍을 정렬한다. 손을 뗀 뒤 1초 동안 자세가 유지되면 안착을 확인한다.",
)
img("solar_pcb/case_01_seat.png", 42, 181, 664, 439, True)
txt(42, 645, "기판을 내려놓은 순간   ·   개발 배치 01   ·   11.20초", 16, False, muted)
txt(744, 208, "10 / 10", 48, True, green)
txt(744, 260, "기판 정렬과 안착에 성공한 배치", 19, True)
txt(744, 299, "같은 방식으로 시험한 핀은 9 / 10이었다.", 17, False, muted)
rect(744, 335, 410, 1, gray)
note(
    744,
    369,
    "8개 구멍의 최대 중심 오차",
    ["기판 양면에서 최대 0.0211 mm 이내였다.", "공칭 나사 지름으로 계산한 목표는 0.05 mm다."],
)
note(
    744,
    497,
    "측정 범위",
    [
        "초기 좌표를 아는 IK 제어기를 사용했다.",
        "기판 외곽과 장착면을 모델링했고 태양전지,",
        "커넥터, 나사 체결은 시험에서 제외했다.",
    ],
    muted,
)
rect(42, 675, 1116, 48, light)
txt(
    61,
    699,
    "학습 시 주의점     파지 목표가 기판 길이 방향으로 0.1 mm만 어긋나도 체결 구멍의 정렬 기준을 벗어났다.",
    18,
    True,
    green,
)
pdf.show_page()

start(
    2,
    "02   /   기하 검사",
    "그리퍼 사이로 들어가고, 놓은 뒤 손가락을 뺄 수 있어야 한다",
    "기판과 핀을 물리 시험에 올렸다. 엔드 캡과 카드는 폭이 크고, 쐐기는 프레임에 놓을 때 양 끝의 여유가 작다.",
)
img("../cp1/overview.png", 42, 173, 1116, 548)
pdf.show_page()

start(
    3,
    "03   /   카메라 검사",
    "손목 영상에서 태양광 기판은 핀보다 94배 많은 픽셀을 차지한다",
    "파지 직전 하강 자세에서 기판은 6,580픽셀, 핀은 70픽셀이다. 위에서 내려다보는 방향과 초기 배치를 고정했다.",
)
img("visibility/comparison.png", 32, 177, 810, 548)
note(
    859, 212, "기판", ["외부 영상에서 27%가 가려져도", "손목에서 104 × 75픽셀 범위에", "외곽이 보인다."]
)
note(
    859,
    386,
    "스위치 핀",
    ["손목에서 폭 6픽셀, 외부에서", "폭 4픽셀에 불과하다. 위치와", "기울기를 구분하기가 까다롭다."],
    orange,
)
note(
    859,
    558,
    "판독 한계",
    ["렌더링한 부품의 면적을 쟀다.", "구멍 중심의 추정 정확도와", "학습 성공률은 미측정이다."],
    muted,
)
pdf.show_page()

start(
    4,
    "04   /   물리 시험",
    "시작 위치 10곳에서 한 번씩 시도했다",
    "부품을 50 mm 이상 들어 1초간 유지하고 약 240 mm 운반했다. 그리퍼를 열고 후퇴한 뒤 1초간 안착 상태를 검사했다.",
)
cols = [54, 124, 300, 466, 634]
row(204, ["배치", "시작 ΔX, ΔY", "기판 오차", "핀 오차"], cols, True)
for j, (a, b) in enumerate(zip(solar["trials"], pin["trials"], strict=True)):
    x, y = a["offset_mm"]

    def err(r):
        return f"{r['max_verify_error_mm']:.4f}" if r["success"] else "관통 한계 초과"

    row(
        244 + j * 38,
        [f"{j + 1:02d}", f"{x:+d}, {y:+d}", err(a), err(b)],
        cols,
        mark=orange if not b["success"] else None,
    )
txt(44, 633, "단위 mm   ·   안착 확인 구간 내 최대 오차", 15, False, muted)
txt(44, 668, "기판은 8개 구멍 중 가장 큰 오차, 핀은 보어 양 끝의 축 오차를 썼다.", 16)
txt(44, 699, "제어기는 실제 초기 XY를 알고 있고 부품 방향은 고정했다.", 16)
img("inhibit_pin/case_01_seat.png", 688, 179, 456, 302, True)
note(
    683,
    515,
    "핀 07번 배치에서 시험 중단",
    [
        "핀 머리와 구멍 입구의 계산상 관통이 3.376 mm로",
        "한계 0.2 mm를 넘었다. 실물 손상으로 해석할 수 없다.",
        "나머지 9건 중 2건에서도 축과 벽이 겹쳤다.",
        "측면 관통을 전부 제외하면 7건만 남는다.",
    ],
    orange,
)
pdf.show_page()
start(
    5,
    "05   /   민감도",
    "파지 위치의 오차가 어느 방향으로 발생하는지가 중요하다",
    "같은 중앙 배치에 접근 오차나 파지 명령 변화를 한 번씩 가했다. 대조 시험은 10개 개발 배치의 점수에서 제외했다.",
)
cols = [54, 347, 529, 765, 1148]
row(204, ["기판 대조 조건", "최대 오차", "판정", "해석"], cols, True)
choices = [
    ("기준 명령", "case_01", "통과", "정확한 초기 좌표를 사용했다."),
    ("폭 방향 X +0.5 mm", "bias_x", "통과", "양쪽 패드가 기판을 가운데로 밀었다."),
    ("폭 방향 X +1.5 mm", "miss_x", "접근 중 충돌", "한쪽 진입 여유 1.061 mm를 초과했다."),
    ("길이 방향 Y +0.1 mm", "fine_y", "안착 · 정렬 미달", "패드가 길이 방향 위치를 보정하지 못했다."),
    ("길이 방향 Y +0.5 mm", "bias_y", "예비 안착 미달", "0.5 mm 예비 기준도 초과했다."),
    ("닫힘 명령 0.032 → 0.041", "higher_grip", "안착 · 정렬 미달", "파지 명령 증가 후 오차가 커졌다."),
]
for i, (label, key, decision, reason) in enumerate(choices):
    r = next(v for v in solar["trials"] + solar["controls"] if v["name"] == key)
    err = r["max_verify_error_mm"]
    row(
        250 + i * 45,
        [label, f"{err:.4f} mm" if err is not None else "측정 전", decision, reason],
        cols,
        h=45,
        mark=ink if r["success"] else orange,
    )
rect(42, 526, 1116, 180, light)
note(
    64,
    565,
    "후속 학습에서 분리해 볼 지표",
    [
        "먼저 두 패드로 들어 올렸는지, 프레임 위에 놓고 후퇴했는지, 오차 0.5 mm 이내로 안착했는지를 확인한다.",
        "그다음 여덟 구멍의 최대 중심 오차가 0.05 mm 이내인지 따로 기록한다. 작은 정렬 오차로 실패한 원인을 구분할 수 있다.",
        "0.05 mm는 지름 2.1 mm 구멍과 M2 나사를 이상적인 원통으로 보았을 때의 값이다. 실제 체결 공차는 미확인이다.",
    ],
)
pdf.show_page()

start(
    6,
    "06   /   결정과 한계",
    "태양광 기판으로 시작하고 회전은 후속 단계에서 검토한다",
    "계획한 100점 배점으로 시험한 두 후보를 비교했다. 점수에는 기술적 판단이 포함되며 ACT의 예상 성공 확률로 해석할 수 없다.",
)
cols = [54, 276, 457, 604, 765, 910, 1044, 1148]
row(
    202, ["후보", "학습 용이성 35", "물리 30", "재사용 15", "연관성 10", "전달력 10", "합계"], cols, True
)
for i, (part, name) in enumerate([("solar_pcb", "태양광 기판"), ("inhibit_pin", "스위치 핀")]):
    v = scores[part]
    row(
        247 + 47 * i,
        [name] + [str(int(x)) for x in v["points"].values()] + [str(int(v["total"]))],
        cols,
        h=47,
    )
note(
    43,
    370,
    "다음 작업의 범위",
    [
        "0단계   고정 위치 시연 한 건으로 자율 재현을 확인한다.",
        "1단계   방향을 고정하고 XY를 ±10 mm 안에서 변경한다.",
        "2단계   ±30 mm로 넓혀 미학습 위치의 성공률을 잰다.",
        "3단계   시간이 남으면 ±5° 회전을 검토한다.",
    ],
)
note(
    629,
    370,
    "모델의 한계",
    [
        "기판은 83 × 100 × 1.6 mm, 질량 25 g을 가정했다.",
        "기판 외곽은 DXF에서, Y 프레임은 STEP에서 가져왔다.",
        "충돌 계산은 평판, 지지 띠와 레일의 근사 형상을 사용한다.",
        "완성 모듈의 파지력 한계와 커넥터 간섭은 확인이 필요하다.",
    ],
    muted,
)
rect(42, 543, 1116, 1, gray)
txt(43, 579, "자료와 재현", 19, True, green)
txt(
    43,
    614,
    "20회 개발 시험과 16회 대조 시험을 1 kHz로 재실행했다. 469,485개 시점에서 판정에 필요한 접촉과 자세를 검사했다.",
    17,
)
txt(
    43,
    646,
    "원본 CAD의 리비전, 좌표계, 질량 추정과 지그 단순화는 저장소의 PHASE2_CAD_EVIDENCE.md 및 CP2 결과 문서에 정리했다.",
    17,
)
txt(
    43,
    699,
    "OreSat 기계 설계  ↗",
    16,
    True,
    green,
    url="https://github.com/oresat/oresat-structure/tree/4c02299f908e8b60afd23ca562b4ec418d51ce56",
)
txt(
    267,
    699,
    "1U 태양광 기판  ↗",
    16,
    True,
    green,
    url="https://github.com/oresat/oresat-solar-hardware/blob/2be97dc431706d57386c4c4c96ae98f98445a45f/1u_panel/kicad/1u_panel.kicad_pcb",
)
txt(500, 699, "ACT 학습 및 자율 실행은 이번 시험에서 제외했다.", 16, False, muted)
pdf.show_page()
pdf.finish()
