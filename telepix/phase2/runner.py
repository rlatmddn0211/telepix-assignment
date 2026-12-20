"""Common 20 Hz command path for solar demonstrations, ACT and independent replay."""

import numpy as np
import mujoco as mj

from ..control import STEPS, interpolate
from ..cp3_raw import CAMS, check
from ..cp4_control import MotionLimiter
from ..robot import measure_jaws, reset, step

LIMIT_MS = 18_000
WARMUP = 6


def images(renderer, data):
    obs = {}
    for name in CAMS:
        renderer.update_scene(data, camera=name)
        obs[name] = renderer.render().copy()
    return obs


class Simulation:
    def __init__(self, model, log=True):
        from .judge import SolarJudge
        check(abs(model.opt.timestep - .001) < 1e-12, "Expected 1 kHz")
        self.model = model
        self.data = reset(model)
        self.judge = SolarJudge(model)
        self.limiter = MotionLimiter(model)
        self.ms = 0
        self.telemetry = [] if log else None
        self.invalid = None

    @property
    def done(self):
        return bool(self.judge.failure or self.judge.success or self.invalid or self.ms >= LIMIT_MS)

    def observe(self):
        d = self.data
        return np.r_[d.qpos[:6], measure_jaws(self.model, d)[0]]

    def advance(self, request):
        check(not self.done, "Attempted to continue a terminal state")
        prev = self.limiter.applied
        try:
            goal = self.limiter.apply(request)
        except ValueError as exc:
            self.invalid = dict(ms=self.ms, executed_ms=0, request=repr(request)[:512], reason=str(exc))
            return None
        for args in interpolate(prev[:6], goal[:6], prev[6], goal[6]):
            step(self.model, self.data, *args)
            mj.mj_forward(self.model, self.data)
            self.ms += 1
            self.judge.update(self.data)
            if self.telemetry is not None:
                self.telemetry.append(self.judge.telemetry())
            if self.judge.failure or self.ms == LIMIT_MS:
                break
        return goal

    def finish(self):
        if not self.done or self.ms == LIMIT_MS:
            self.judge.finish()
        result = self.judge.summary()
        if self.invalid:
            result.update(success=False, failure="control_failed", invalid=self.invalid)
        result.update(elapsed_ms=self.ms, limit_ms=LIMIT_MS, limiter=self.limiter.summary())
        return result


def script(model, offset, error=(0, 0), case=None):
    from .trial import commands
    from .bench import SOLAR
    for phase, _, (_, q, _, g) in commands(model, case or SOLAR, offset, error):
        yield phase, np.r_[q, g]
