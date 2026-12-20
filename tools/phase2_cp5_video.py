"""Render CP5 paired 20 Hz controls, including any partial last command, for review.

The camera is a diagnostic view. Every pose, metric and event comes from an
audited trace. No policy inference, state interpolation or simulated regrasp.
"""
import argparse
from pathlib import Path
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from telepix.cp3_raw import check, digest
from telepix.phase2.bench import TARGET
from telepix.phase2.cp5_sources import PARENTS, ROOT
from telepix.phase2.placements import read
from telepix.phase2.recorder import create, load
from telepix.phase2.video import camera, render
from telepix.phase2.views import font, text

OUT = Path("results/phase2/cp5/videos")
W, H, PW, PH = 1600, 900, 750, 398
PAPER, WHITE, LINE = "#f2f6f8", "#ffffff", "#cfdee5"
INK, GRAY, TEAL, RED, GOLD = "#102a40", "#4b6576", "#007862", "#b24323", "#a75900"
BLUE, MINT = "#285fad", "#8ee7d6"
CLIPS = {
    1: ("01-A-empty", "A_train_20_01_3100", "빈손 이동을 막으려면 언제 다시 정렬해야 할까"),
    2: ("02-A-collision", "A_train_15_00_2900", "기판 충돌 224 ms 전, 하강을 멈추고 중심을 맞춘다"),
    3: ("03-B-grip", "B_train_23_00_4500", "패드 하중이 줄어들 때 파지를 유지할 수 있을까"),
    4: ("04-C-transfer", "C_train_04_01_6700", "기판을 든 채 멈춘 상태에서 운반을 재개한다"),
}
PHASE = dict(brake="감속", clear="상공 복귀", reopen="그리퍼 재개방", center="중심 정렬",
             descend="하강", close="닫힘", grasp="파지 확인", lift="상승", hold="공중 유지",
             stabilize="하중 안정화", transfer="운반", align="프레임 접근", seat="안착",
             release="그리퍼 열기", retreat="후퇴", verify="정밀도 확인")
FAIL = dict(no_grasp="접촉 없음", collision="기판 충돌", slip="패드 하중 상실",
            unstable_seat="운반 정체")


def label(draw, x, y, s, size=20, color=INK, bold=True, anchor="lm", width=500):
    while font(size, bold).getlength(s) > width and size > 14:
        size -= 1
    check(font(size, bold).getlength(s) <= width, f"Label overflow {s}")
    text(draw, x, y, s, size, color, bold, anchor)


def tag(p, x, y, s, color=INK, fg=WHITE):
    width = round(font(18, True).getlength(s)) + 28
    p.rounded_rectangle((x, y, x+width, y+36), radius=6, fill=color)
    label(p, x+14, y+17, s, 18, fg)


class Pair:
    def __init__(self, number):
        self.number = number
        self.name, branch, self.title = CLIPS[number]
        if number == 3:
            primary = ROOT / "attempts" / (branch + ".json")
            if primary.exists() and not read(primary)["success"]:
                branch = "B_train_23_00_4300"
        folder = ROOT / "branches" / branch
        r, t = load(folder)
        attempt = read(ROOT / "attempts" / (branch + ".json"))
        check(attempt["native_replay"] and digest(folder / "audit.json") == attempt["source"]
              and r["success"] and r["id"] == branch, "Unverified teacher")
        original = PARENTS / "raw" / r["parent_id"]
        p, u = load(original)
        check(not p["success"] and p["id"] == r["parent_id"] and p["xy_um"] == r["xy_um"]
              and digest(original / "audit.json") == r["parent_sha256"], "Changed parent")
        self.ms = r["branch_ms"]
        k = self.ms // 50
        check(self.ms in u["query_ms"] and t["ms"][0] == self.ms
              and t["signature"][0] == u["signature"][k] == r["handover_signature"]
              and np.array_equal(t["qpos"][0], u["qpos"][k]), "Handover state mismatch")
        self.parent, self.expert = p, r
        self.poses = [dict(zip(u["ms"], u["qpos"])),
                      dict(zip(np.r_[u["ms"][:k], t["ms"]], np.vstack([u["qpos"][:k], t["qpos"]])))]
        self.z = [u["telemetry"], np.vstack([u["telemetry"][:self.ms], t["telemetry"]])]
        self.ends = [p["elapsed_ms"], r["elapsed_ms"]]
        check([len(z) for z in self.z] == self.ends, "Incomplete telemetry")
        self.begin, self.end = self.ms-1200, max(self.ends)
        self.correction = r["intervention_role"] == "recovery"
        self.view = self.z[0][299, 12:15] / 1000
        self.phase = t["phase"]
        self.graph = [self.plot(side) for side in (0, 1)]

    def plot(self, side):
        """Gap to frame for PCB and hand, on identical axes. Stop at termination."""
        card = Image.new("RGB", (PW, 122), WHITE)
        p = ImageDraw.Draw(card)
        label(p, 18, 16, "목표까지 수평 거리  ·  mm", 17, GRAY)
        for x, s, c in [(390, "그리퍼", BLUE), (515, "기판", TEAL), (630, "인계", GOLD)]:
            p.line((x, 17, x+24, 17), fill=c, width=3)
            label(p, x+32, 16, s, 17, c)
        fx = lambda t: 56+round((PW-83)*(t-self.begin)/(self.end-self.begin))
        fy = lambda v: 88-round(52*v/270)
        for value in (250, 0):
            p.line((56, fy(value), PW-27, fy(value)), fill=LINE)
            label(p, 44, fy(value), str(value), 15, GRAY, False, "rm")
        p.line((fx(self.ms), 33, fx(self.ms), 92), fill=GOLD, width=2)
        for t in [self.begin, self.ms, (self.ms+self.end)//2, self.end]:
            label(p, fx(t), 107, f"{t/1000:.2f} s", 14, GOLD if t == self.ms else GRAY,
                  True, "rm" if t == self.end else "mm")
        z = self.z[side]
        ticks = list(range(self.begin, len(z), 10)) + [len(z)]
        for j, c in [(9, BLUE), (12, TEAL)]:
            v = np.linalg.norm(z[np.array(ticks)-1, j:j+2]-TARGET, axis=1)
            p.line([(fx(t), fy(d)) for t, d in zip(ticks, v)], fill=c, width=3)
        return card, fx, fy

    def cam(self, side, ms):
        # Only the review camera interpolates, never the actual poses.
        focus = self.view + [0, 0, .016]
        wide = np.array([.6, 0, .106, .481, 151, -32])
        detail = np.r_[focus, .169, 96, -10]
        t0 = self.ms + (250 if self.number in (1, 3) else 350)
        if self.number == 1:
            detail = np.r_[self.view + [0, 0, .04], .257, 103, -16]
        if self.number == 3:
            detail = np.r_[self.view + [0, .012, .019], .199, 96, -12]
        if self.number == 4:
            detail = wide
        def blend(a, b, origin, duration):
            w = np.clip((ms-origin)/duration, 0, 1)
            return a + (b-a) * w*w*(3-2*w)
        params = blend(detail, wide, t0, 750)
        if side:
            goal = np.array([.6, .12, .078, .238, 112, -23])
            params = blend(params, goal, self.expert["events_ms"]["align"], 1100)
        return camera(params[:3], *params[3:])

    def note(self, ms, final):
        if final:
            return ("판정 결과  ·  동일 배치에서 시작한 전문가 시연",
                    f"후퇴 후 1초 동안 8개 구멍의 최대 평면 오차는 {self.expert['max_verify_error_mm']:.4f} mm였다. "
                    "정밀 조립 기준은 0.05 mm 이하다.")
        if ms < self.ms:
            return ("공통 구간  ·  ACT 200K", "두 화면은 같은 ACT 실행이다. 인계 전까지 관절 상태, 기판 위치, 접촉 이력과 남은 시간이 모두 같다.")
        if ms == self.ms:
            z = self.z[0][ms-1]
            dx, dy = z[9:11]-z[12:14]
            if self.number == 1:
                s = f"손이 기판 중심에서 X {dx:+.2f} mm, Y {dy:+.2f} mm 벗어나 있다. 오른쪽은 이 상태에서 손을 다시 열고 정렬한다."
            elif self.number == 2:
                s = f"손의 X 편차는 {dx:+.2f} mm다. 패드와 기판이 평행해도 좁은 쪽에 {abs(dx)-(z[1]-83)/2:.2f} mm가 부족하다."
            elif self.number == 3:
                s = ("받침대에서 떨어진 뒤 두 패드의 하중이 줄었다. 원본은 155 ms 뒤 한쪽 하중을 잃는다."
                     if self.correction else "기판이 아직 받침대 위에 있다. 떨어지기 전에 전문가가 이어받은 예방 사례다.")
            else:
                s = "상승 유지가 끝난 지 1초가 지났다. 기판이 출발점에서 목표의 반대 방향으로 조금 벗어난 채 멈춰 있다."
            return (f"인계 시점  ·  {ms/1000:.3f}초", s)
        ev = self.expert["events_ms"]
        if ms >= ev["release"]:
            return ("해제와 후퇴", "프레임이 기판을 지지한 뒤 그리퍼를 열고 30 mm 이상 후퇴한다. 이때부터 정밀도를 1초간 확인한다.")
        if ms >= ev["align"]:
            return ("프레임 위에서 정렬", "오른쪽은 안착부를 확대했다. 기판 중심과 회전을 함께 맞춰 구멍 8개의 평면 오차를 줄인다.")
        if ms >= ev["hold"] and ms >= self.ms + 2100:
            return ("기판의 이동 거리", "아래 그래프에서 파란 선은 그리퍼, 초록 선은 기판을 나타낸다. 기판과 목표 사이 거리가 줄어드는지 본다.")
        cues = {
            1: "왼쪽 손이 프레임으로 이동해도 기판은 출발점에 있다. 오른쪽은 기판 양옆에 패드를 맞추고 파지를 확인한다.",
            2: "원본에서는 오른쪽 패드가 기판 윗면에 닿는다. 전문가는 하강을 멈추고 기판 위로 올라가 중심을 맞춘다.",
            3: "왼쪽은 4.655초에 한쪽 패드의 하중을 잃는다. 오른쪽은 양쪽 패드의 하중을 유지한 뒤 다시 상승한다.",
            4: "그리퍼가 기판을 쥔 위치를 기준으로, 프레임 위에 도착할 때 기판 중심과 회전이 맞도록 이동한다.",
        }
        return ("인계 후  ·  오른쪽은 IK 전문가가 제어", cues[self.number])

    def status(self, side, ms):
        if ms == self.ends[side]:
            return ("정밀 성공" if side else FAIL[self.parent["failure"]]) + "  ·  종료 화면 고정"
        if ms == self.ms:
            return "인계 직전  ·  같은 물리 상태"
        if side and ms > self.ms:
            return PHASE[self.phase[(ms-self.ms)//50-1]]
        for key, name in [("hold", "상승 유지 통과"), ("lift", "50 mm 상승"),
                          ("liftoff", "받침대 이탈"), ("grasp", "파지 확인"), ("touch", "접촉")]:
            if self.parent["events_ms"].get(key, 99999) <= ms:
                return name
        return "접촉 전"

    def frame(self, sim, renderer, ms, hold=False):
        final = ms == self.end
        canvas = Image.new("RGB", (W, H), PAPER)
        p = ImageDraw.Draw(canvas)
        p.rectangle((0, 0, W, 126), fill=INK)
        role = "복구" if self.correction else "예방"
        line = f"OreSat     /     CP5     /     {self.expert['branch_kind']}     ·     전문가 {role} 시연"
        label(p, 38, 29, line, 19, MINT, width=880)
        label(p, 36, 81, self.title, 37, WHITE, width=1220)
        label(p, W-38, 29, f"{self.parent['placement_id']}     /     인계   {self.ms/1000:.3f} s",
              19, "#d2e3ef", True, "rm")
        label(p, W-38, 81, "장면 정지" if hold else "실시간  ·  20 Hz", 22, MINT, True, "rm")
        for side, x in enumerate((38, 812)):
            t = min(ms, self.ends[side])
            ended = t == self.ends[side]
            tone = TEAL if side else RED
            caption = "ACT 200K  →  IK 전문가" if side else "ACT 200K  ·  원본"
            p.rounded_rectangle((x-1, 141, x+PW, 802), radius=12, fill=WHITE, outline=LINE)
            p.rounded_rectangle((x+14, 156, x+21, 183), radius=3, fill=tone)
            label(p, x+36, 169, caption, 23)
            label(p, x+PW-16, 169, f"{t/1000:.3f} s", 23, tone, True, "rm")
            sim.data.qpos[:] = self.poses[side][t]
            sim.data.time = t/1000
            mj.mj_fwdPosition(sim.model, sim.data)
            canvas.paste(render(renderer, sim.data, self.cam(side, t)), (x, 198))
            tag(p, x+12, 210, self.status(side, t), tone if ended else INK)
            z = self.z[side][t-1]
            force = ("좌우 패드 하중", f"{z[2]:.2f} / {z[3]:.2f} N")
            height = ("기판 상승", f"{z[7] if abs(z[7]) > .005 else 0:.2f} mm")
            offset = ("손과 기판의 X 편차", f"{z[9]-z[12]:+.2f} mm")
            opening = ("실측 내폭", f"{z[1]:.2f} mm")
            error = ("구멍 최대 오차", f"{z[8]:.4f} mm" if z[8] < 1 else f"{z[8]:.2f} mm")
            if self.number == 2 and t <= self.expert["events_ms"]["touch"]:
                metrics = offset, opening, error
            else:
                metrics = force, height, error
            for j, (key, value) in enumerate(metrics):
                u = x+18+j*247
                label(p, u, 618, key, 18, GRAY, False)
                label(p, u, 649, value, 24, tone if j == 2 else INK, width=218)
            card, fx, fy = self.graph[side]
            canvas.paste(card, (x, 675))
            p.line((x+16, 672, x+PW-16, 672), fill=LINE)
            u = x+fx(t)
            p.line((u, 708, u, 767), fill=INK, width=2)
            for j, c in [(9, BLUE), (12, TEAL)]:
                v = 675 + fy(np.linalg.norm(z[j:j+2]-TARGET))
                p.ellipse((u-5, v-5, u+5, v+5), fill=c, outline=WHITE)
        heading, note = self.note(ms, final)
        p.rectangle((0, 813, W, H), fill="#dfedf0" if final else "#e4ecf2")
        label(p, 39, 837, heading, 18, TEAL if final else BLUE, width=1500)
        label(p, 39, 870, note, 22, INK, width=1516)
        return canvas

    def images(self, preview=False):
        sim = create(self.parent)
        sim.model.vis.headlight.ambient[:] = [.58, .58, .58]
        sim.model.vis.headlight.diffuse[:] = [.65, .65, .65]
        with mj.Renderer(sim.model, PH, PW) as renderer:
            before = self.ends[0] if self.ends[0] < self.ends[1] else self.ms+1800
            preview_ticks = [self.ms, ((before+49)//50)*50, self.end]
            for ms in range(self.begin, self.end+1, 50):
                if preview and ms not in preview_ticks:
                    continue
                repeat = 1
                if ms == self.begin:
                    repeat = 22
                elif ms == self.ms:
                    repeat = 45
                elif ms == self.end:
                    repeat = 60
                elif ms-50 < self.ends[0] <= ms and self.ends[0] < self.ends[1]:
                    repeat = 22
                yield self.frame(sim, renderer, ms, repeat > 1), repeat


def produce(number, preview=False):
    pair = Pair(number)
    if preview:
        thumbs = Image.new("RGB", (960, 3*540))
        for i, (im, _) in enumerate(pair.images(True)):
            thumbs.paste(im.resize((960, 540)), (0, i*540))
        thumbs.save(f"/tmp/cp5-review-{number}.jpg", quality=94)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / (pair.name+".mp4")
    tmp = dst.with_suffix(".tmp.mp4")
    count = 0
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as dest:
        stream = dest.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.options = dict(crf="17", preset="fast", threads="3", g="40")
        for image, repeat in pair.images():
            for _ in range(repeat):
                count += 1
                for packet in stream.encode(av.VideoFrame.from_image(image)):
                    dest.mux(packet)
        for packet in stream.encode():
            dest.mux(packet)
    with av.open(str(tmp)) as source:
        stream = source.streams.video[0]
        check(stream.average_rate == 20 and stream.width == W and stream.height == H
              and sum(1 for f in source.decode(video=0)) == count, "Invalid video export")
    tmp.replace(dst)
    print(dst, pair.expert["id"], count, "frames", count/20, "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=int, choices=CLIPS)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    for key in ([args.clip] if args.clip else CLIPS):
        produce(key, args.preview)
