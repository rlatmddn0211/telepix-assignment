"""Render the 20 fixed validation rollouts from saved MuJoCo control boundaries."""

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from telepix.phase2.bench import SOLAR, SOURCE, make_bench
from telepix.phase2.recorder import load
from telepix.phase2.video import camera, render
from telepix.phase2.views import text

ROOT = Path("outputs/phase2/cp4/act200k/eval/200000/val20")
OUT = Path("results/phase2/cp4/review")
WORK = Path("outputs/phase2/cp4/review_work")

W, H = 1920, 1080
PW, PH, BAR = 348, 144, 36
BG, INK, GREEN, RED = "#f3f6f7", "#102a40", "#087968", "#b64826"
SUB, LINE = "#496477", "#c9d6df"
BANDS = ("−10 ~ −6", "−6 ~ −2", "−2 ~ +2", "+2 ~ +6", "+6 ~ +10")
ROWS = (
    ("검증 위치", None, "한 칸은 4 × 4 mm  ·  대각선 제외"),
    ("기판 접촉", "touch", "허용 접촉을 한 번 이상 기록"),
    ("양쪽 파지", "grasp", "양쪽 패드가 100 ms 연속 지지"),
    ("받침대 이탈", "liftoff", "파지 상태로 받침대에서 분리"),
    ("50 mm 상승", "lift", "기판이 기준 높이까지 상승"),
)
LABELS = {"drop": "받침대 재접촉", "slip": "파지 상실", "collision": "충돌"}


def coords(cell):
    return 118 + (cell % 5) * 358, 109 + (4 - cell // 5) * 190


class Panel:
    def __init__(self, path):
        r, t = load(path)
        self.cell, self.name = r["cell"], r["placement_id"]
        self.events, self.end = r["events_ms"], r["elapsed_ms"]
        self.times, self.qpos = t["ms"], t["qpos"]
        self.z = t["telemetry"][:, 11] - t["telemetry"][:, 14]
        self.sha = r["policy"]["checkpoint"]
        assert self.times[-1] == self.end and r["split"] == "val"
        assert r["kind"] == "policy" and r["policy"]["steps"] == 193050
        assert self.cell == (r["xy_um"][0] + 10000)//4000 + 5*((r["xy_um"][1] + 10000)//4000)
        assert list(t["telemetry_columns"][[11, 14]]) == ["tcp_z_mm", "part_z_mm"]
        assert r["rail_mm"] == -3 and r["case"]["part"] == SOLAR.part
        assert np.all(np.diff(self.times)[:-1] == 50)
        if r["failure"] == "no_grasp":
            self.reason = "파지 미달" if "touch" in self.events else "접촉 없음"
        else:
            self.reason = LABELS[r["failure"]]
        self.cache = {}

    def tile(self, ms, model, d, cam, renderer):
        k = min(self.end, ms)
        if k in self.cache:
            return self.cache[k]
        idx = np.searchsorted(self.times, k)
        assert self.times[idx] == k
        d.qpos[:] = self.qpos[idx]
        d.time = k/1000
        mj.mj_fwdPosition(model, d)
        done = k == self.end
        grasp = self.events.get("grasp", 99999) <= k
        touched = self.events.get("touch", 99999) <= k
        color = (GREEN if grasp else RED if done and self.reason == "충돌"
                 else SUB if done else INK)
        card = Image.new("RGB", (PW, PH + BAR), color)
        card.paste(render(renderer, d, cam), (0, BAR))
        pen = ImageDraw.Draw(card)
        if done:
            status = f"{self.reason}   {k/1000:.3f} s"
        else:
            event = "파지" if grasp else "접촉" if touched else ""
            status = f"{event}    ΔZ {self.z[k-1]:.1f} mm"
        text(pen, 10, 16, self.name, 18, "white", True)
        text(pen, PW-10, 16, status, 18, "white", True, "rm")
        if done:
            tag = "파지 후 종료" if grasp else "종료"
            pen.rounded_rectangle((8, BAR+PH-32, 124 if grasp else 60, BAR+PH-6), 6, color)
            text(pen, 66 if grasp else 34, BAR+PH-20, tag, 16, "white", True, "mm")
        # Keep terminal tiles frozen at their own exact stop tick.
        if done:
            self.cache[k] = card
        return card


def background():
    img = Image.new("RGB", (W,H), BG)
    pen = ImageDraw.Draw(img)
    pen.rectangle((0,0,W,96), fill=INK)
    text(pen, 34, 43, "08", 34, "#6ce0c8", True)
    text(pen, 110, 43, "검증 위치 20곳의 동시 재생", 36, "white", True)
    text(pen, 622, 45, "ACT 200K   /   OreSat 기판     ·     ΔZ는 그리퍼 기준점과 기판 중심의 높이 차", 21, "#dfebef")
    text(pen, 58, 146, "Y (mm)", 18, GREEN, True, "mm")
    text(pen, 58, 1058, "X (mm)", 18, GREEN, True, "mm")
    for i, label in enumerate(BANDS):
        x, y = coords(i * 6)
        text(pen, 58, y+89, label, 18, INK, True, "mm")
        text(pen, x+PW//2, 1058, label, 19, INK, True, "mm")
    return img


def movie_frame(ms, speed, panels, bg, model, d, cam, renderer):
    canvas = bg.copy()
    draw = ImageDraw.Draw(canvas)
    for p in panels:
        canvas.paste(p.tile(ms, model, d, cam, renderer), coords(p.cell))
    for i, (title,key,note) in enumerate(ROWS):
        x,y = coords(24-6*i)
        n = sum(p.events.get(key, 99999) <= ms for p in panels) if key else 20
        draw.rounded_rectangle((x,y,x+PW-1,y+BAR+PH-1), radius=14, fill="white", outline=LINE)
        text(draw, x+18, y+26, title, 21, INK, True)
        text(draw, x+PW-18, y+26, "누적" if i else "XY 시작 범위", 17, SUB, False, "rm")
        text(draw, x+18, y+78, f"{n} / 20" if i else "±10 mm", 41, GREEN if n else INK, True)
        draw.rounded_rectangle((x+18,y+116,x+PW-18,y+123), radius=4, fill="#e1e9ed")
        if n:
            draw.rounded_rectangle((x+18,y+116,x+18+(PW-36)*n//20,y+123), radius=4, fill=GREEN)
        text(draw, x+18, y+149, note, 18, SUB)
    text(draw, 1630, 45, speed, 23, "#7ae6cb", True, "rm")
    text(draw, W-28, 43, f"{ms/1000:05.2f} s", 34, "white", True, "rm")
    return canvas


def schedule():
    yield 300, "시작 위치", 20
    for ms in range(350, 2501, 50):
        yield ms, "1배속", 1
    for ms in range(2550, 3501, 50):
        yield ms, "0.5배속", 2
    for ms in range(3550, 4651, 50):
        yield ms, "0.25배속", 4
    for ms in range(4700, 5001, 50):
        yield ms, "0.5배속", 2
    for ms in range(5200, 18000, 200):
        yield ms, "4배속", 1
    yield 18000, "최종 결과", 80


def run(preview=False):
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    panels = [Panel(p) for p in sorted((ROOT / "raw").glob("act_val_*"))]
    assert {p.cell for p in panels} == set(range(25)) - set(range(0,25,6))
    assert len({p.sha for p in panels}) == 1 and len(panels) == 20
    model = make_bench(SOLAR, rail_height=-3)
    data = mj.MjData(model)
    cam = camera(np.r_[SOURCE, 72] / 1000, 0.155, 99, -14)
    bg = background()
    with mj.Renderer(model, PH, PW) as renderer:
        def frame(ms, speed):
            return movie_frame(ms, speed, panels, bg, model, data, cam, renderer)
        if preview:
            frame(4300, "0.25배속").save(WORK / "preview.png")
            frame(18000, "최종 결과").save(WORK / "end.png")
            return
        with av.open(str(OUT / "08-validation.mp4"), "w", options={"movflags":"+faststart"}) as dest:
            stream = dest.add_stream("libx264", rate=20)
            stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
            stream.options = {"preset":"fast", "crf":"17", "threads":"4"}
            for ms,speed,repeats in schedule():
                img = frame(ms, speed)
                if ms == 4300:
                    img.save(WORK / "08.png")
                for _ in range(repeats):
                    for packet in stream.encode(av.VideoFrame.from_image(img)):
                        dest.mux(packet)
            for packet in stream.encode():
                dest.mux(packet)


if __name__ == "__main__":
    run()
