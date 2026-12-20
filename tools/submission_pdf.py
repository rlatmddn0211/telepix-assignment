"""Build the Korean four-page summary from published data with system Python.

Needs python3-cairo, python3-gi-cairo, gir1.2-gtk-3.0 and fonts-noto-cjk.
Run /usr/bin/python3 tools/submission_pdf.py from a Linux checkout.
"""
import csv
import json
from math import pi
from pathlib import Path

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, Pango, PangoCairo

root = Path(__file__).resolve().parents[1]
sub = root / "results/submission"
p2 = root / "results/phase2"
url = "https://github.com/rlatmddn0211/telepix-assignment"
blob = url + "/blob/main/"
stats = json.loads((sub / "test100/metrics.json").read_text())
with (sub / "test100/trials.csv").open() as stream:
    runs = list(csv.DictReader(stream))
with (sub / "test100/diagnostics.csv").open() as stream:
    diagnostics = list(csv.DictReader(stream))
r = stats["reached"]
if (len(runs), r["grasp"], r["hold"], r["transfer"], r["seat"], stats["successes"]) != (100, 54, 36, 36, 0, 0):
    raise ValueError("Update the narrative for the new trial set")
if sum(float(t["max_progress_pct"] or 0) >= 90 for t in diagnostics) != 8:
    raise ValueError("Progress metric changed")
ink, gray, teal, red = "10283C", "485F71", "007467", "B54A26"
line, light, mint, white = "D7E3E7", "F1F5F7", "E2F5EF", "FFFFFF"
pdf = cairo.PDFSurface(str(sub / "report.pdf"), 595.28, 841.89)
pdf.set_metadata(cairo.PDF_METADATA_TITLE, "OreSat 1U 태양광 기판 조립 | ACT 자율 평가")
c = cairo.Context(pdf)
c.scale(595.28 / 900, 841.89 / 1273)


def color(code):
    c.set_source_rgb(*[v/255 for v in bytes.fromhex(code)])


def rect(x, y, w, h, code):
    color(code)
    c.rectangle(x, y, w, h)
    c.fill()


def text(x, y, s, pt=18, col=ink, bold=False, width=780, height=50, link=None, right=False):
    layout = PangoCairo.create_layout(c)
    font = Pango.FontDescription("Noto Sans CJK KR")
    font.set_absolute_size(pt * Pango.SCALE)
    if bold:
        font.set_weight(Pango.Weight.BOLD)
    layout.set_font_description(font)
    layout.set_spacing(4 * Pango.SCALE)
    layout.set_width(int(width * Pango.SCALE))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_text(str(s), -1)
    if right:
        layout.set_alignment(Pango.Alignment.RIGHT)
    w, h = layout.get_pixel_size()
    if h > height or x+w > 860:
        raise ValueError((s, x, y, w, h, height))
    if link:
        c.tag_begin(cairo.TAG_LINK, f"uri='{link}'")
    color(col)
    c.move_to(x, y)
    PangoCairo.show_layout(c, layout)
    if link:
        c.tag_end(cairo.TAG_LINK)


def picture(path, x, y, w):
    image = GdkPixbuf.Pixbuf.new_from_file(str(path))
    c.save()
    c.translate(x, y)
    c.scale(w / image.get_width(), w / image.get_width())
    Gdk.cairo_set_source_pixbuf(c, image, 0, 0)
    c.paint()
    c.restore()


def header(page, section):
    rect(60, 48, 24, 5, teal)
    text(95, 36, "ROBOT LEARNING     /     ASSEMBLY AI", 15, teal, True)
    text(460, 36, section, 15, gray, True, 380, right=True)
    rect(60, 78, 780, 1, line)
    rect(60, 1198, 780, 1, line)
    text(60, 1212, "TelePIX    /    Physical AI Fellowship     ·     2026.12.20", 14, gray)
    text(577, 1211, "저장소", 14, teal, True, 74, link=url)
    text(660, 1211, "전체 보고서", 14, teal, True, 100, link=blob + "REPORT.md")
    text(761, 1211, f"0{page}   /   04", 14, ink, True, 79, right=True)


def heading(y, s):
    text(60, y, s, 24, ink, True)


def para(y, s, height=100):
    text(60, y, s, 17.8, gray, height=height)


def table(y, rows, widths, h=45, accent=None):
    assert sum(widths) == 780
    for i, row in enumerate(rows):
        top = y + i*h
        rect(60, top, 780, h, ink if not i else mint if i == accent else light if i % 2 == 0 else white)
        x = 60
        for j, (s, width) in enumerate(zip(row, widths, strict=True)):
            text(x+12, top+(h-25)/2, s, 16.2,
                 white if i == 0 else teal if i == accent else ink,
                 i in (0, accent), width-24, h-5, right=j > 0)
            x += width
    rect(60, y + len(rows)*h, 780, 1, line)


def caption(y, s, dest):
    text(60, y, s, 15, teal, True, link=blob + dest)


header(1, "01     /     최종 자율 평가")
picture(sub / "poster.jpg", 60, 104, 780)
caption(551, "결과 영상 보기   ↗     66.55초  ·  전문가 성공과 ACT 실패 사례", "results/submission/assembly.mp4?raw=true")
text(60, 603, "OreSat 기판 조립   /   새 초기 위치 100곳", 34, ink, True, height=62)
para(671, "ACT는 36회 이송을 시작했다. 모두 안착 전에 한쪽 패드가 하중을 잃었다.\n프레임에 놓고 그리퍼 해제와 후퇴까지 마친 자율 조립은 없었다.")
for i, (a, b) in enumerate([("파지 확정",54), ("상승·유지 후 이송",36), ("정밀 조립 완료",0)]):
    x = 60 + 264*i
    rect(x, 764, 252, 124, light if i < 2 else ink)
    text(x+19, 778, a, 17, gray if i < 2 else white, True, 217)
    text(x+17, 810, f"{b} / 100", 36, teal if i < 2 else white, True, 215, 65)
heading(922, "시험은 어떻게 분리했나")
para(970, "기판의 X·Y 초기 변위는 각각 ±10 mm, 회전과 프레임은 고정했다. 학습 50곳과 검증 20곳을 분리하고, 검증 결과로 Base 300K와 팔·그리퍼 전체 시간 앙상블을 선택했다. 학습 전에 확정한 별도 100곳에서 전문가 개입 없이 각 한 번씩 실행했다.", 127)
para(1081, "IK 전문가는 시작 위치를 알고 동작한다. 학습 시연의 변환본을 다시 실행한 50회는 모두 성공했다. 이 기록은 ACT 자율 평가와 분리했다.")
caption(1157, "시험 100곳의 단계별 기록과 종료 사유   ↗", "results/submission/test100/trials.csv")
c.show_page()

header(2, "02     /     물리 모델과 전문가 시연")
text(60, 104, "폭 83 mm 기판을 다루는 단일 팔", 35, ink, True, height=65)
para(174, "두산 A0912 URDF에서 6축의 좌표계·관성·관절 한계와 시각·충돌 메시를 옮겼다. 마지막 링크에 MuJoCo Menagerie의 2F-85를 결합한 뒤 순기구학, 관절 왕복, 그리퍼 개폐와 충돌을 점검했다.")
for i, (part, label) in enumerate([("grasp", "01    양쪽 가장자리 파지"), ("transfer", "02    고정 프레임으로 이송"), ("final", "03    해제 후 정렬 확인")]):
    x = 60+264*i
    picture(p2 / f"cp2/solar_pcb/case_01_{part}.png", x, 272, 252)
    text(x, 422, label, 15, gray, True, 252)
caption(460, "IK 전문가의 물리 시연   ↗", "results/phase2/cp2/solar_pcb/case_01.mp4?raw=true")
para(510, "OreSat 1U 기판의 DXF를 1.6 mm 두께로 돌출하고 Y 프레임 STEP을 변환했다. 기판은 83 × 100 mm, 질량은 25 g, 마찰계수는 0.60으로 가정했다. 자유 물체의 외곽과 지지면 접촉을 계산했다. 실장품과 나사 체결은 제외했다.", 120)
heading(634, "18초 안에 만족해야 하는 조건")
for y, title, body in [
        (692, "파지", "받침대 위에서 양쪽 패드의 법선력이 100 ms 동안 연속으로 양수"),
        (739, "이송", "50 mm 이상 상승해 1초 유지, 상대 미끄러짐 1 mm 및 기울기 3° 이내"),
        (786, "해제", "안착 후 접촉이 사라지고 내폭이 80 mm 이상이면 TCP가 30 mm 후퇴"),
        (833, "정렬", "후퇴 후 1초간 지지력 양수, 높이 오차 0.1 mm, 기울기 0.5° 이내")]:
    rect(60, y-8, 780, 1, line)
    text(62, y, title, 17, teal, True, 90)
    text(167, y, body, 16.5, ink, width=670, height=35)
rect(60, 884, 780, 58, mint)
text(80, 898, "정밀 성공     대응 구멍 8개 각각의 평면 중심 오차가 같은 1초 내내 0.05 mm 이내", 17, teal, True, 747, 34)
heading(974, "시연 50건에서 학습한 관측과 행동")
para(1024, "전문가는 초기 좌표를 사용해 역기구학과 5차 보간으로 경로를 만들었다. 20 Hz로 관측·행동 13,200행과 외부·손목 RGB 26,400장을 LeRobot v3에 저장했다. 정책에는 두 영상과 실측 관절각 6개, 패드 내폭만 제공했다. 물체 좌표와 접촉력은 정책 입력에서 제외했다.", 115)
caption(1157, "로봇·CAD와 데이터 검증 기록   ↗", "docs/PHASE2_CP3_RESULTS.md")
c.show_page()

header(3, "03     /     모방학습과 모델 선택")
text(60, 104, "어떤 변화가 이송으로 이어졌나", 35, ink, True, height=65)
para(172, "LeRobot ACT에 사전학습하지 않은 ResNet-18과 조건부 VAE를 사용했다. 배치 16, AdamW, 학습률 0.00001, 행동 L1 손실과 KL 가중치 10으로 학습했다. 초기 200K 모델에서 정상 시연 연장과 복구 데이터 혼합을 각각 시험했다.", 120)
heading(285, "실험 A    실패 경로에서 복원한 상태의 교정 시연을 추가했다")
table(345, [
    ["검증 20곳 · 200 ms 갱신", "파지", "50 mm 상승", "조립 완료"],
    ["초기 ACT    200K", 6, 0, 0],
    ["정상 시연 추가 100K", 7, 0, 0],
    ["복구 시연 5% 혼합 추가 100K", 0, 0, 0],
    ["복귀 구간 보강 후 추가 50K", 0, 0, 0]],
    [382, 103, 151, 144], 42)
para(576, "실제 실패 경로에서 만든 40건과 합성 224건을 사용했다. 학습 관측에서 Y축 양방향 교정 정답은 69/99쌍에서 85/99쌍으로 늘었지만 복구 300K의 자율 파지는 0/20이었다. 하강과 상승을 보강한 50K 실험에서도 마지막 모델의 파지는 0/20이었다.", 113)
heading(695, "실험 B    Base 300K를 고정하고 예측 결합 방식을 바꿨다")
modes = [
    ("200 ms    새 예측 4개 순차 실행", "exec4_none"),
    ("200 ms    그리퍼 두 예측 평균", "exec4_gripper_pair"),
    ("50 ms      최신 예측만 실행", "exec1_none"),
    ("50 ms      그리퍼 시간 앙상블", "exec1_gripper_exp"),
    ("50 ms      팔·그리퍼 전체 시간 앙상블", "exec1_all_exp")]
rows = [["같은 검증 20곳", "파지", "상승", "이송 시작", "완료"]]
for title, mode in modes:
    run = json.loads((p2 / "exp4/val20" / mode / "metrics.json").read_text())
    rows.append([title, *(run["reached"][k] for k in ("grasp", "lift", "transfer")), run["successes"]])
table(757, rows, [387, 94, 92, 119, 88], 41, 5)
para(1027, "선택한 정책은 50 ms마다 관절각 6개와 그리퍼 명령을 20시점 예측한다. 같은 실행 시각에 대한 예측들을 지수 가중 평균해 한 명령을 적용한다. 새로 렌더링한 영상의 미세한 차이로 기준 모델의 상승 횟수는 실험 A와 B에서 한 건 달랐다.", 112)
caption(1157, "검증 20곳의 반복 측정과 해제 진단   ↗", "results/phase2/exp45_report.md")
c.show_page()

header(4, "04     /     실패 분석과 실물 이식")
text(60, 104, "파지 전후에 나타난 네 가지 실패", 35, ink, True, height=65)
para(175, "점 하나는 고정된 시험 위치 한 곳이다. 기준점 (600, −120) mm에서 X는 그리퍼가 닫히는 방향, Y는 기판 평면의 다른 방향이다. 첫 종료 사유로 100회를 구분했다.")
reasons = [
    ("collision", red, "기판 면 충돌", "13건 모두 하강 시 한쪽 X 여유가 음수"),
    ("no_grasp", "8460A4", "파지 확정 전 들림", "받침대·양쪽 패드 동시 하중 26~93 ms"),
    ("drop", "386AAA", "받침대 재접촉", "18건 모두 최대 상승량이 0.25 mm 미만"),
    ("slip", teal, "이송 중 하중 상실", "안착 전 한쪽 패드 하중이 0 N으로 감소")]
colors = {k: code for k, code, _, _ in reasons}
x0, y0, side = 105, 287, 306
text(60, 244, "초기 Y 변위 (mm)", 14, gray, True)
rect(x0, y0, side, side, light)
for n in range(6):
    p = side*n/5
    rect(x0+p, y0, 1, side, line)
    rect(x0, y0+p, side, 1, line)
    text(x0+p-16, y0+side+5, str(4*n-10), 13, gray, width=35)
    text(57, y0+p-11, str(10-4*n), 13, gray, width=36, right=True)
text(270, 625, "초기 X 변위 (mm)", 14, gray, True)
for row in runs:
    x = x0 + side*(.5 + int(row["x_um"])/20000)
    y = y0 + side*(.5 - int(row["y_um"])/20000)
    c.new_path()
    c.arc(x, y, 4.6, 0, 2*pi)
    color(colors[row["terminal"]])
    c.fill()
for i, (key, code, title, label) in enumerate(reasons):
    y = 270+94*i
    rect(456, y+8, 11, 19, code)
    text(483, y, title, 18, ink, True, 266)
    text(726, y-1, str(stats["reasons"][key]) + "회", 19, code, True, 112, right=True)
    text(483, y+38, label, 15.8, gray, width=355, height=45)
rect(60, 682, 780, 133, mint)
text(80, 697, "가장 가까이 간 사례    /    test_17_02", 19, teal, True)
text(80, 742, "9.722초에 기판 중심이 목표에서 수평 2.24 mm까지 접근했다. 그 순간 출발점보다 51.29 mm 높은 상태였고 10.553초에 오른쪽 패드 하중을 잃었다.", 17.5, ink, width=730, height=69)
heading(848, "실물 이식 전에 확인할 사항")
for y, a, b in [
    (908, "물리·치구", "한쪽 여유가 1.06 mm다. 공구 중심, 실장부 간섭, 패드 변형, 질량과 허용 파지력을 함께 측정해 더미 기판으로 검증한다."),
    (985, "카메라", "외부·손목 카메라를 보정하고 반사와 가림을 시험한다. 조명, 카메라 자세와 마찰을 실측 범위에서 무작위화한다."),
    (1063, "제어 지연", "렌더링 포함 11,412회 중 첫 질의가 364.67 ms로 50 ms를 넘었다. 예열 후 센서 동기화와 통신 지연, 정지 조건을 검증한다.")]:
    text(60, y, a, 17.5, teal, True, 120)
    text(192, y, b, 17.2, gray, width=646, height=72)
caption(1157, "설치와 재현 절차   ↗", "docs/SUBMISSION_SETUP.md")
c.show_page()
pdf.finish()
