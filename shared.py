"""Observation, command-rate limit, and portable policy shared by training and inference."""
from pathlib import Path

import numpy as np

CONTROL_DT = 0.02
LIMIT = np.deg2rad(80.0)
SERVO_SPEED = 8.73  # rad/s, nominal unloaded speed, applied as a command slew limit
OBS_SIZE = 10


def body_up(qpos, xp=np):
    """World-up vector expressed in the base sensor frame for a MuJoCo wxyz quaternion."""
    w, x, y, z = (qpos[..., i] for i in range(3, 7))
    return xp.stack((2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), axis=-1)


def observations(qpos, qvel, last_cmd, prev_cmd, xp=np):
    """Use gravity direction, local gyro, and command history without joint encoders."""
    return xp.concatenate((body_up(qpos, xp), xp.clip(qvel[..., 3:6] / 10., -3., 3.),
                           last_cmd, prev_cmd), axis=-1)


def advance_command(previous, action, dt=CONTROL_DT, xp=np):
    """Slew in normalized target units so PWM can be updated exactly once per 20 ms."""
    max_change = float(SERVO_SPEED * dt / LIMIT)
    target = xp.clip(action, -1., 1.)
    return xp.clip(previous + xp.clip(target - previous, -max_change, max_change), -1., 1.)


def target_angles(command):
    return command * float(LIMIT)


def load_policy(path):
    """Load the NumPy actor, with bounded, normalized servo target outputs."""
    with np.load(Path(path), allow_pickle=False) as archive:
        weights = [archive[f"actor_w{i}"].copy() for i in range(3)]
        biases = [archive[f"actor_b{i}"].copy() for i in range(3)]
        if weights[0].shape[1] != OBS_SIZE:
            raise ValueError("Expected a 10-input free-body policy")

    def forward(obs):
        z = np.tanh(obs @ weights[0].T + biases[0])
        z = np.tanh(z @ weights[1].T + biases[1])
        return z @ weights[2].T + biases[2]

    def predict(observation):
        obs = np.asarray(observation, dtype=np.float32)
        prediction = forward(obs)
        return np.tanh(prediction)

    return predict
