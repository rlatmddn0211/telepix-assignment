"""Stateful 20 Hz command limits and stage-independent 1 kHz CP4 execution."""

from math import ceil

import mujoco as mj
import numpy as np

from .build import HOME
from .control import MARGIN, MAX_ACCEL, MAX_SPEED, PERIOD, STEPS, interpolate
from .events import EPS, EventJudge
from .robot import step
from .task import SOCKET

WARMUP_STEPS = 6
MAX_TICKS = 15_000
MAX_DELTA_CLOSURE = .08
_DV = MAX_ACCEL * PERIOD
_BRAKE_STEPS = np.arange(1, ceil(MAX_SPEED / _DV) + 1)
_HOME_OPEN = np.r_[HOME, 0.]


class CP4Judge(EventJudge):
    """Retain CP3 rebound tolerance, recheck insertion if a grip returns."""

    def _assess(self, s):
        if self._letting_go and self._release_z is None:
            # CP3 latched the first loss of either pad all the way to full opening.
            # A re-grasp must resume contact/slip checks. Even without a re-grasp,
            # departing the socket before separation invalidates the old latch.
            if min(s.left, s.right) > 0 or s.radial > .003 + EPS or SOCKET[2] - s.tip_z < .015 - EPS:
                self._letting_go = self._ready = False
        super()._assess(s)


def _brake(distance):
    """Largest next speed that permits a complete stop within distance."""
    v = np.maximum(distance[:, None], 0) / (PERIOD * _BRAKE_STEPS)
    v += (_BRAKE_STEPS - 1) * (_DV / 2)
    return np.minimum(MAX_SPEED, v.min(axis=1))


class MotionLimiter:
    """Limit absolute goals using only the previously sent target and velocity."""

    def __init__(self, model):
        lower, upper = model.jnt_range[:6].T
        self.lower, self.upper = lower + MARGIN, upper - MARGIN
        self.applied = _HOME_OPEN.copy()
        self.velocity = np.zeros(6)
        self.commands = self.limited = self._run = self._longest = 0
        self._axis_counts = np.zeros(7, dtype=int)
        self._max_correction = np.zeros(7)
        self._speed = self._acceleration = self._closure = 0.

    def apply(self, request):
        target = np.asarray(request)
        if target.shape != (7,) or target.dtype.kind not in "fiu":
            raise ValueError("Expected six joint targets and one closure")
        target = target.astype(np.float64, copy=False)
        if not np.isfinite(target).all():
            raise ValueError("Non-finite request")
        q, g = self.applied[:6], self.applied[6]
        delta = target[:6] - q
        if (abs(delta) >= np.pi).any():
            raise ValueError("Requested joint jump of at least pi")
        low = np.maximum(self.velocity - _DV, -_brake(q - self.lower))
        high = np.minimum(self.velocity + _DV, _brake(self.upper - q))
        if (low - high > EPS).any():
            raise ValueError("No feasible velocity in the braking envelope")
        # Merge roundoff-sized inversions, and preserve feasible commands exactly.
        crossed = low > high
        low[crossed] = high[crossed] = (low[crossed] + high[crossed]) / 2
        want = delta / PERIOD
        speed = np.clip(want, low, high)
        next_q = np.where(speed == want, target[:6], q + PERIOD * speed)
        next_q = np.clip(next_q, self.lower, self.upper)
        next_g = np.clip(target[6], max(0., g - MAX_DELTA_CLOSURE), min(1., g + MAX_DELTA_CLOSURE))
        next_v = (next_q - q) / PERIOD
        goal = np.r_[next_q, next_g]

        correction = abs(goal - target)
        active = correction > EPS
        self.commands += 1
        self._axis_counts += active
        self._max_correction = np.maximum(self._max_correction, correction)
        if active.any():
            self.limited += 1
            self._run += 1
            self._longest = max(self._longest, self._run)
        else:
            self._run = 0
        self._speed = max(self._speed, float(abs(next_v).max()))
        self._acceleration = max(self._acceleration, float(abs(next_v - self.velocity).max()/PERIOD))
        self._closure = max(self._closure, float(abs(next_g - g)))
        self.velocity, self.applied = next_v, goal
        return goal.copy()

    def summary(self):
        return {"commands": self.commands, "limited": self.limited,
                "fraction": self.limited / max(self.commands, 1), "max_consecutive": self._longest,
                "axis_limited": self._axis_counts.tolist(),
                "max_abs_correction": self._max_correction.tolist(),
                "peak_speed_rad_s": self._speed, "peak_accel_rad_s2": self._acceleration,
                "max_delta_closure": self._closure}


class Controller:
    """One controller per fresh reset. No policy, IK or task geometry is consulted."""

    def __init__(self, model, data, *, on_tick=None, judge=None):
        if data.time != 0 or abs(model.opt.timestep - .001) > EPS:
            raise ValueError("Expected a fresh reset with a 1 ms timestep")
        self.model, self.data = model, data
        self.judge = CP4Judge(model) if judge is None else judge
        self.limiter = MotionLimiter(model)
        self.on_tick = on_tick
        self.ticks = 0
        self.stop_reason = self._detail = self._invalid = None

    @property
    def applied(self):
        return self.limiter.applied.copy()

    @property
    def done(self):
        return self.stop_reason is not None

    def abort(self, code, detail):
        """Preserve the first stop, including inference or invalid-command errors."""
        if not self.done:
            self.stop_reason, self._detail = code, str(detail)

    def _execute(self, previous, target):
        for args in interpolate(previous[:6], target[:6], previous[6], target[6]):
            step(self.model, self.data, *args)
            mj.mj_forward(self.model, self.data)
            self.ticks += 1
            self.judge.update(self.data)
            if self.on_tick is not None:
                self.on_tick(self.data, self.judge)
            if self.ticks == MAX_TICKS:
                self.judge.finish()
            if self.judge.failure:
                self.abort(self.judge.failure, self.judge.detail)
            elif self.judge.success:
                self.stop_reason = "success"
            if self.done:
                return

    def warmup(self):
        if self.ticks or self.done:
            raise RuntimeError("Initialization can be performed only once")
        for _ in range(WARMUP_STEPS):
            self._execute(_HOME_OPEN, _HOME_OPEN)
            if self.done:
                break

    def advance(self, request):
        """Apply one target for up to 50 ms. Invalid requests consume no tick."""
        if self.done or self.ticks < WARMUP_STEPS * STEPS:
            raise RuntimeError("Expected a warmed-up, active controller")
        previous = self.applied
        try:
            target = self.limiter.apply(request)
        except (ValueError, TypeError, OverflowError) as exc:
            self._invalid = repr(request)[:512]
            self.abort("control_failed", f"{self.ticks} ms: {exc}")
            return None
        self._execute(previous, target)
        return target

    def finish(self):
        """Return a JSON-ready terminal result, classifying short traces once."""
        if not self.done:
            self.judge.finish()
            self.stop_reason = "success" if self.judge.success else self.judge.failure
            self._detail = self.judge.detail
        result = self.judge.summary()
        result.update(stop_reason=self.stop_reason, detail=self._detail,
                      failure=None if self.stop_reason == "success" else self.stop_reason,
                      invalid_request=self._invalid, limiter=self.limiter.summary())
        return result
