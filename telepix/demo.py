"""Play the CP1 motion test in the viewer or export a synchronized MP4."""

import argparse
from functools import lru_cache
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .robot import DURATION, HAND_START, command, load_model, measure_jaws, reset, step


def view(model):
    """A windowed viewer that also works on X11 displays without a primary monitor."""
    import glfw

    if not glfw.init():
        raise SystemExit("No display. Use MUJOCO_GL=egl python -m telepix.demo --video outputs/cp1.mp4")
    window = glfw.create_window(1140, 730, "A0912 + Robotiq 2F-85   |   CP 01", None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("Cannot create OpenGL window. Use headless video mode.")
    glfw.make_context_current(window)
    # Pace by the monotonic clock even when the X server has no refresh rate.
    glfw.swap_interval(0)
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
    scene = mj.MjvScene(model, maxgeom=500)
    opt = mj.MjvOption()
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    cam.distance = 1.48
    data = reset(model)
    paused = False

    def key(_, code, scancode, action, mods):
        nonlocal paused
        if action == glfw.PRESS:
            if code == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif code == glfw.KEY_SPACE:
                paused = not paused

    def scroll(_, dx, dy):
        cam.distance = np.clip(cam.distance * 0.90 ** dy, 0.15, 4)

    glfw.set_key_callback(window, key)
    glfw.set_scroll_callback(window, scroll)
    x, y = glfw.get_cursor_pos(window)
    dt = model.opt.timestep
    last = time.monotonic()
    remaining = 0.0
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.monotonic()
            if not paused:
                remaining += min(now - last, 0.1)
            last = now
            while remaining >= dt:
                step(model, data, *command(data.time % DURATION))
                remaining -= dt
            nx, ny = glfw.get_cursor_pos(window)
            if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
                cam.azimuth -= 0.3 * (nx - x)
                cam.elevation = np.clip(cam.elevation - 0.3 * (ny - y), -89, 0)
            x, y = nx, ny
            viewport = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mj.mj_fwdPosition(model, data)
            mj.mjv_updateScene(model, data, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            mj.mjr_render(viewport, scene, context)
            glfw.swap_buffers(window)
            time.sleep(max(0, 1 / 60 - (time.monotonic() - now)))
    finally:
        context.free()
        glfw.destroy_window(window)
        glfw.terminate()


@lru_cache
def font(size, style=""):
    from PIL import ImageFont

    name = "DejaVuSans" + style + ".ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size)


def dashboard(model, data, overview, detail):
    from PIL import Image, ImageDraw

    ink, line, soft, white, mint = "#101b29", "#324053", "#a1b5cc", "#f2f6fb", "#66e6c5"
    page = Image.new("RGB", (1600, 900), ink)
    draw = ImageDraw.Draw(page)

    def label(x, y, text, size, color=white, face="", anchor="lm"):
        draw.text((x, y), text, fill=color, font=font(size, face), anchor=anchor)

    t = round(data.time, 6)
    q, _, _ = command(t)
    active = int((t - 1) // 2) if 1 <= t < HAND_START else -1
    gap = max(0, 1000 * measure_jaws(model, data)[0])
    tcp = data.site("tcp").xpos * 1000

    # Both views and all readouts come from the same physics step.
    for renderer, camera, xy in ((overview, "overview", (0, 90)), (detail, "detail", (1140, 90))):
        renderer.update_scene(data, camera=camera)
        page.paste(Image.fromarray(renderer.render()), xy)

    draw.line((1140, 90, 1140, 395), fill=ink, width=3)
    draw.rectangle((32, 23, 38, 66), fill=mint)
    label(58, 45, "CP 01", 24, mint, "-Bold")
    label(179, 45, "Doosan A0912  +  Robotiq 2F-85", 30, white, "-Bold")
    label(1180, 45, "MuJoCo", 21, soft)
    label(1566, 45, f"{t:05.2f} / {DURATION:.2f} s", 22, white, "Mono", "rm")
    label(1172, 436, "Jaw opening", 22, soft)
    label(1566, 436, f"{gap:4.1f} mm", 27, mint, "Mono-Bold", "rm")
    draw.rectangle((1172, 465, 1566, 469), fill=line)
    draw.rectangle((1172, 465, 1172 + int(394 * min(1, gap / 85)), 469), fill=mint)
    for x, title, anchor in ((1172, "JOINT", "lm"), (1400, "TARGET", "rm"), (1566, "ACTUAL", "rm")):
        label(x, 513, title, 17, soft, "-Bold", anchor)
    for i in range(6):
        y = 558 + i * 45
        color = mint if active == i else white
        if active == i:
            draw.rectangle((1140, y - 21, 1599, y + 21), fill="#1e3d47")
            draw.rectangle((1140, y - 21, 1145, y + 21), fill=mint)
        label(1172, y, f"J{i + 1}", 22, color, "-Bold")
        for x, value, text_color in ((1400, q[i], soft), (1566, data.qpos[i], color)):
            deg = round(float(np.rad2deg(value)), 1) or 0.0
            label(x, y, f"{deg:.1f}°", 22, text_color, "Mono", "rm")

    stage = "Home position"
    if active >= 0:
        stage = f"Joint {active + 1} sweep"
    elif t >= HAND_START:
        if t < 15.4:
            stage = "Gripper closure"
        elif t < 17:
            stage = "Gripper release"
    draw.rectangle((0, 820, 1599, 823), fill=line)
    draw.rectangle((0, 820, round(1600 * t / DURATION), 823), fill=mint)
    label(34, 861, stage, 25, mint, "-Bold")
    label(548, 861, "TCP   /   mm", 20, soft, "-Bold")
    for i, name in enumerate("XYZ"):
        label(756 + 290 * i, 861, f"{name}  {tcp[i]:7.2f}", 22, white, "Mono")
    return page


def record(model, path):
    import av

    path.parent.mkdir(exist_ok=True, parents=True)
    data = reset(model)
    fps = 30
    tick = 0
    dt = model.opt.timestep
    with (mj.Renderer(model, 730, 1140) as overview, mj.Renderer(model, 306, 460) as detail,
          av.open(str(path), "w", options={"movflags": "+faststart"}) as output):
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height = 1600, 900
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17", "preset": "fast"}
        for frame in range(round(DURATION * fps)):
            while tick < round(frame / fps / dt):
                step(model, data, *command(tick * dt))
                tick += 1
            mj.mj_fwdPosition(model, data)
            page = dashboard(model, data, overview, detail)
            if frame == fps // 2:
                page.save(path.with_suffix(".png"))
            output.mux(stream.encode(av.VideoFrame.from_image(page)))
        output.mux(stream.encode())
    print(f"Saved {path} and {path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, metavar="PATH", help="Write H.264 MP4 and a PNG preview")
    args = parser.parse_args()
    model = load_model()
    if args.video:
        record(model, args.video)
    else:
        view(model)


if __name__ == "__main__":
    main()
