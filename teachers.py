"""Timed, open-loop demonstrators used only to initialize the learned closed-loop actor."""
import numpy as np

from shared import CONTROL_DT


def target(pose, time_s, recipe="dual"):
    """Return normalized hip/knee targets for a settled face (front/back = world +/-X; left/right = +/-Y)."""
    tick = time_s / CONTROL_DT
    knee_scale = .45 if recipe == "dual" else 0.
    if pose in ("front", "back"):
        direction = 1. if pose == "front" else -1.
        return np.array([direction, direction * knee_scale]) * float(tick < 20.)
    if pose not in ("left", "right"):
        raise ValueError(f"Unknown demonstration pose {pose!r}")
    if tick < 20.:
        hip = 1.
    elif tick < 40.:
        hip = -1.
    else:
        hip = -max(0., 1. - (tick - 40.) / 50.)
    knee = (1. if pose == "right" else -1.) * knee_scale * (-hip) if tick >= 20. else 0.
    return np.array([hip, knee])
