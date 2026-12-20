"""Scaled CAD overlays and static MuJoCo renders for the OreSat review."""

from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from .scene import PARTS

NAMES = {
    "solar_pcb": ("01", "태양광 기판", "Solar PCB"),
    "inhibit_pin": ("02", "배터리 스위치 핀", "Inhibit Pin"),
    "end_cap": ("03", "상단 엔드 캡", "End Cap"),
    "card_wedge": ("04", "카드 고정 쐐기", "Card Wedge"),
    "card": ("05", "일반 전자기판", "Card PCB"),
    "frame_y": ("REF", "Y 프레임", "Y Frame"),
}
PCB = ("solar_pcb", "card", "end_cap")
INK, MUTED, PAPER, LINE = "#122f42", "#4d667a", "#f3f7f8", "#ccdadf"
GREEN, BLUE, RED = "#007668", "#35567f", "#bb4d22"
PAD, BOARD, OVERLAP = "#7799c0", "#2ab59d", "#e46132"
EDGE, SCALE = 640, 4  # Every orthographic view shows 160 mm by 160 mm.


@lru_cache(None)
def font(size, heavy):
    root = Path("/usr/share/fonts/opentype/noto")
    path = root / ("NotoSansCJK-Bold.ttc" if heavy else "NotoSansCJK-Regular.ttc")
    if not path.exists():
        raise FileNotFoundError(f"Install fonts-noto-cjk for Korean labels ({path})")
    return ImageFont.truetype(str(path), size, index=1)


def text(draw, x, y, value, size=22, color=INK, heavy=False, anchor="lm"):
    draw.text((x, y), value, fill=color, anchor=anchor, font=font(size, heavy))


def _hull(points):
    pts = sorted(set(map(tuple, points)))

    def half(seq):
        out = []
        for x, y in seq:
            while len(out) >= 2:
                (a, b), (c, d) = out[-2:]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                out.pop()
            out.append((x, y))
        return out

    return half(pts)[:-1] + half(pts[::-1])[:-1]


def project(surface, jaw, axes):
    """Silhouette of the triangulated mesh, as opposed to its convex hull."""
    coords, faces = surface
    n = EDGE * 3
    ppu = SCALE * 3
    image = Image.new("RGB", (n, n), "white")
    draw = ImageDraw.Draw(image)
    for i in range(0, n, ppu * 10):
        tone = "#cadae2" if i == n // 2 else "#eff3f5"
        draw.line((i, 0, i, n), fill=tone, width=3)
        draw.line((0, i, n, i), fill=tone, width=3)

    def screen(points):
        return np.rint(points[:, axes] * [ppu, -ppu] + n // 2).astype(int)

    mesh = Image.new("L", image.size)
    mask = ImageDraw.Draw(mesh)
    xy = screen(coords).tolist()
    for a, b, c in faces:
        mask.polygon([tuple(xy[a]), tuple(xy[b]), tuple(xy[c])], fill=255)
    pads = Image.new("L", image.size)
    mask = ImageDraw.Draw(pads)
    for vertices in jaw["corners_mm"].values():
        mask.polygon(_hull(screen(np.array(vertices)).tolist()), fill=255)
    image.paste(PAD, (0, 0, n, n), pads)
    image.paste(BOARD, (0, 0, n, n), mesh)
    image.paste(OVERLAP, (0, 0, n, n), ImageChops.multiply(mesh, pads))
    image = image.resize((EDGE, EDGE), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    draw.line(
        (32, 602, 32, 614, 32, 608, 32 + 20 * SCALE, 608, 32 + 20 * SCALE, 602, 32 + 20 * SCALE, 614),
        fill=INK,
        width=3,
    )
    text(draw, 125, 607, "20 mm", 20, INK, True)
    text(draw, 606, 607, " · ".join("XYZ"[i] for i in axes), 20, MUTED, True, "rm")
    return image


def _status(info):
    item = info["centered"]
    margin = min(item["left_mm"], item["right_mm"])
    return margin, GREEN if item["status"] == "clear" else RED


def _paste(page, image, xy, size):
    page.paste(image.resize(size, Image.Resampling.LANCZOS), xy)


def render_all(folder, info, surface, scene):
    model, data = scene
    name = info["part"]
    images = {}
    with mj.Renderer(model, 720, 960) as renderer:
        for camera, view in [("overview", "robot"), ("inspection", "closeup")]:
            renderer.update_scene(data, camera=camera)
            if view == "closeup":
                # A shadow from the forearm may cover the part in the detail view.
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            images[view] = Image.fromarray(renderer.render())
    for view, axes in [("top", (0, 1)), ("front", (0, 2)), ("side", (1, 2))]:
        images[view] = project(surface, info["jaws"], axes)
    for key, image in images.items():
        image.save(folder / f"{key}.png")

    page = Image.new("RGB", (1540, 1170), PAPER)
    draw = ImageDraw.Draw(page)
    uid, title, eng = NAMES[name]
    text(draw, 40, 45, f"{uid}   /   {title}    {eng}", 36, INK, True)
    text(draw, 1500, 45, "OreSat    ·    A0912 + 2F-85    /    정적 비교", 22, MUTED, True, "rm")
    for i, view in enumerate(("robot", "closeup")):
        _paste(page, images[view], (40 + 492 * i, 90), (476, 357))

    margin, color = _status(info)
    x, end = 1050, 1500
    text(draw, x, 108, "접근 시 한쪽 최소 여유", 23, MUTED, True)
    text(draw, x, 163, f"{margin:+.3f} mm", 46, color, True)
    draw.line((x, 208, end, 208), fill=LINE, width=2)
    low, high = info["entry_band_mm"]
    for j, (key, value) in enumerate(
        (
            ("패드 내폭", info["jaws"]["inner_mm"]),
            ("패드 외폭", info["jaws"]["outer_mm"]),
            ("패드 구간의 부품 폭", high - low),
            ("90° 회전 시 폭", np.ptp(info["yaw_degrees"]["90"]["limits_mm"])),
        )
    ):
        text(draw, x, 236 + j * 45, key, 22, MUTED)
        text(draw, end, 236 + j * 45, f"{value:.3f} mm", 23, INK, True, "rm")
    text(
        draw, x, 421, "외곽    " + " × ".join(f"{q:.1f}" for q in info["size_mm"]) + " mm", 22, INK, True
    )
    text(
        draw,
        40,
        478,
        "크기 비교용 분해도    ·    부품을 패드 중심보다 51 mm 아래에 띄운 모습",
        20,
        MUTED,
    )
    text(
        draw,
        x,
        478,
        "DXF 기반   /   두께 1.6 mm 가정" if name in PCB else "STEP 기반   /   도면 치수 대조",
        20,
        MUTED,
    )
    names = (("top", "평면"), ("front", "정면"), ("side", "측면"))
    for i, (view, label) in enumerate(names):
        left = 40 + 492 * i
        _paste(page, images[view], (left, 525), (476, 476))
        text(draw, left + 19, 553, label, 21, INK, True)
    for left, tone, label in ((40, BOARD, "부품"), (177, PAD, "패드"), (313, OVERLAP, "투영 겹침")):
        draw.rectangle((left, 1038, left + 22, 1060), fill=tone)
        text(draw, left + 34, 1048, label, 21, MUTED)
    text(
        draw,
        1500,
        1048,
        "세 도면은 중심을 일치시킨 동일 축척 정투영도다. 구분선 한 칸은 10 mm다.",
        20,
        MUTED,
        False,
        "rm",
    )
    draw.line((40, 1088, 1500, 1088), fill=LINE, width=2)
    msg = {
        "solar_pcb": "기판 외곽만 비교했다. 태양전지와 커넥터를 포함한 모듈의 여유는 확인이 필요하다.",
        "card": "카드 외곽을 감싸는 방향에서 폭이 부족하다. 레일 안쪽 공간과 파지 지점은 별도 검토한다.",
        "end_cap": "최대 외곽 폭과 패드가 실제로 지나는 구간의 폭을 구분한다. 다른 파지 지점은 별도 검토한다.",
        "card_wedge": "끝단은 둥글고 쐐기 단면은 기울어져 있다. 여유가 있어도 양쪽 접촉이 안정적이라는 보장은 없다.",
        "inhibit_pin": "진입 폭은 지름 5.4 mm 머리 기준이다. 축 지름은 4.5 mm로, 작은 접촉면과 자세를 별도 검토한다.",
        "frame_y": "장착 상대물의 치수 확인용이다. 세 도면의 주황색은 투영이 겹치는 위치만 보여 준다.",
    }[name]
    text(draw, 40, 1124, msg, 22, INK)
    page.save(folder / "comparison.png")


def overview(folder, info, destination):
    page = Image.new("RGB", (1856, 1020), PAPER)
    draw = ImageDraw.Draw(page)
    text(draw, 40, 58, "OreSat  조립 후보 다섯 종", 39, INK, True)
    text(draw, 1815, 58, "2F-85    /    최대 개방 내폭 85.121 mm", 25, MUTED, True, "rm")
    for i, name in enumerate(PARTS):
        uid, title, _ = NAMES[name]
        x = 40 + i * 358
        row = info[name]
        text(draw, x, 142, uid + "   " + title, 24, INK, True)
        for key, y, height in [("closeup", 182, 258), ("top", 456, 344)]:
            with Image.open(folder / name / (key + ".png")) as im:
                _paste(page, im, (x, y), (344, height))
        low, high = row["entry_band_mm"]
        margin, color = _status(row)
        text(draw, x, 835, f"진입 폭    {high - low:.2f} mm", 22, MUTED)
        text(draw, x, 878, f"한쪽 여유    {margin:+.3f} mm", 25, color, True)
    draw.line((40, 918, 1816, 918), fill=LINE, width=2)
    text(
        draw,
        40,
        954,
        "위는 부품을 51 mm 낮춰 보여 준 분해도다. 아래는 중심을 맞춘 평면도다. 주황색은 패드와 부품이 겹치는 구간이다.",
        21,
        INK,
    )
    text(
        draw,
        40,
        989,
        "01 · 03 · 05는 두께 1.6 mm를 가정한 기판 외곽이다. 02는 머리의 최대 폭을 사용했다. 파지 안정성은 별도 시험 대상이다.",
        20,
        MUTED,
    )
    page.save(destination)
