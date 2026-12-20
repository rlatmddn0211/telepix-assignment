"""Shared 20 Hz arm commands and 1 kHz simulation setpoints for CP2."""

import numpy as np

PERIOD = 0.05
STEPS = 50
MARGIN = 0.05
MAX_SPEED = 0.6
MAX_ACCEL = 1.2


class PlanError(ValueError):
    """Reject a plan without clipping or silently retrying a failed motion."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class RateLimitError(PlanError):
    """A continuous joint path needs more time before execution."""


def interpolate(q0, q1, g0, g1):
    """Yield (rad, normalized closure, rad/s) at times [0, 50) ms.

    Interpolate from the last command, not from the measured joint state.
    The following command starts at q1, g1.
    """
    delta = q1 - q0
    dq = delta / PERIOD
    for j in range(STEPS):
        u = j / STEPS
        yield q0 + u * delta, g0 + u * (g1 - g0), dq


def check_limits(model, path, phase):
    """Check a rest-to-rest segment of absolute arm commands at 20 Hz."""
    lower, upper = model.jnt_range[:6].T
    outside = (path < lower + MARGIN) | (path > upper - MARGIN) | ~np.isfinite(path)
    if np.any(outside):
        i, axis = np.argwhere(outside)[0]
        raise PlanError("path_limit",
                        f"{phase}[{i}] J{axis + 1} = {path[i, axis]:.6g} rad "
                        f"violates {MARGIN} rad joint margin")
    delta = np.diff(path, axis=0)
    if np.any(np.abs(delta) >= np.pi):
        i, axis = np.argwhere(np.abs(delta) >= np.pi)[0]
        raise PlanError("path_limit",
                        f"{phase}[{i}] J{axis + 1} discontinuity of {delta[i, axis]:.6g} rad")
    velocity = delta / PERIOD
    acceleration = np.diff(velocity, axis=0, prepend=np.zeros((1, 6)),
                           append=np.zeros((1, 6))) / PERIOD
    for values, bound, units in ((velocity, MAX_SPEED, "rad/s"),
                                 (acceleration, MAX_ACCEL, "rad/s^2")):
        absolute = np.abs(values)
        if absolute.max() > bound + 1e-10:
            i, axis = np.unravel_index(absolute.argmax(), absolute.shape)
            raise RateLimitError(
                "path_limit",
                f"{phase}[{i}] J{axis + 1} peak {absolute[i, axis]:.6g} {units} exceeds {bound}",
            )
