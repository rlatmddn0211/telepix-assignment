"""Position control, measured jaw opening and a repeatable CP1 motion sequence."""

import mujoco as mj
import numpy as np

from .build import HOME, MODEL


def load_model():
    if not MODEL.is_file():
        raise FileNotFoundError("Run python tools/fetch_assets.py and python -m telepix.build")
    return mj.MjModel.from_xml_path(str(MODEL))


def reset(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    return data


def step(model, data, q_target, closure, dq_target=None):
    """Command six angles in radians and a normalized closing signal for one step."""
    # Position actuator torque = kp*(ctrl - q) - kv*dq. Bias compensation
    # stays inside the same actuator range & torque limits as feedback.
    kp = model.actuator_gainprm[:6, 0]
    bias = data.qfrc_bias[:6]
    if dq_target is not None:
        bias = bias - model.actuator_biasprm[:6, 2] * dq_target
    data.ctrl[:6] = q_target + bias / kp
    data.ctrl[6] = 255 * closure
    mj.mj_step(model, data)


def measure_jaws(model, data):
    """Signed inner gap, and midpoint between pad faces in world coordinates (m).

    TCP +X points from the left finger to the right. The minimum gap uses
    the support point of each of the four boxes, including any pad tilt.
    """
    x = data.site("tcp").xmat.reshape(3, 3)[:, 0]
    center = np.zeros(3)
    width = 0.0
    for side, sign in (("left", -1), ("right", 1)):
        edges = []
        for index in (1, 2):
            geom = data.geom(f"{side}_pad{index}")
            axes = geom.xmat.reshape(3, 3)
            size = model.geom_size[geom.id]
            edges.append(sign * (geom.xpos @ x) - np.abs(x @ axes) @ size)
            # Both local pad frames have their -Y face towards the gap.
            center += (geom.xpos - axes[:, 1] * size[1]) * 0.25
        width += min(edges)
    return float(width), center


# Seconds, joint amplitudes in degrees. Move only one input at a time.
EXCURSION = np.deg2rad([24, 12, -16, 34, 22, 62])
DURATION = 18.0
HAND_START = 13.0


def _ramp(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def command(t):
    """One second at home, six 2-second joint sweeps, then close and reopen."""
    q = HOME.copy()
    dq = np.zeros(6)
    closure = 0.0
    if 1.0 <= t < HAND_START:
        index = int((t - 1) // 2)
        local = t - 1 - 2 * index
        # Hold each endpoint for 0.35 s so settling is measured separately.
        u = min(local, 1.65 - local) / 0.65
        q[index] += EXCURSION[index] * _ramp(u)
        if 0 < u < 1:
            dq[index] = EXCURSION[index] * 6 * u * (1 - u) / 0.65
            if local >= 1.0:
                dq[index] *= -1
    elif t >= HAND_START:
        closure = _ramp(min(t - HAND_START, HAND_START + 3.4 - t))
    return q, closure, dq
