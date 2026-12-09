"""Export a trained SG90 actor to a freestanding C99 header (libm only)."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from shared import CONTROL_DT, LIMIT, OBS_SIZE, SERVO_SPEED
from shared import advance_command, load_policy, observations, target_angles


def literal(value):
    # Nine significant digits round-trip any IEEE-754 float32 coefficient.
    text = format(float(np.float32(value)), ".9g")
    return (text if "." in text or "e" in text else text + ".0") + "f"


def array_decl(name, array):
    flat = np.ravel(array)
    lines = [", ".join(literal(item) for item in flat[i:i+8]) for i in range(0, flat.size, 8)]
    return f"static const float {name}[{flat.size}] = {{\n    " + ",\n    ".join(lines) + "\n};"


def generate(policy_path):
    with np.load(policy_path, allow_pickle=False) as pack:
        weights = [np.asarray(pack[f"actor_w{i}"], dtype=np.float32) for i in range(3)]
        biases = [np.asarray(pack[f"actor_b{i}"], dtype=np.float32) for i in range(3)]
        if "mirror" in pack and bool(pack["mirror"]):
            raise ValueError("3-D controller expects an unconstrained joint policy")
        for key, expected in [("control_dt", CONTROL_DT), ("limit_rad", LIMIT)]:
            if key in pack and not np.isclose(float(pack[key]), expected):
                raise ValueError(f"Checkpoint {key} is incompatible with this controller.")
    inputs = OBS_SIZE
    for w, b in zip(weights, biases):
        if w.ndim != 2 or w.shape[1] != inputs or b.shape != (w.shape[0],) or not w.shape[0]:
            raise ValueError("Invalid dense-layer dimensions in checkpoint")
        if not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError("Checkpoint contains a nonfinite coefficient")
        inputs = w.shape[0]
    if inputs != 2:
        raise ValueError("Policy must return two joint targets")
    h0, h1 = weights[0].shape[0], weights[1].shape[0]
    constants = "\n\n".join(
        array_decl(f"sg90_{kind}{i}", arr)
        for i in range(3) for kind, arr in (("w", weights[i]), ("b", biases[i]))
    )
    digest = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    return f"""/* SG90 two-axis free-root self-righting policy, trained NPZ SHA-256 {digest}.
 * Call sg90_init once with the last commanded joint angles, relative to neutral.
 * Call sg90_step every 20 ms with world-up unit vector expressed in the base IMU
 * frame and body-frame gyro [x,y,z] in rad/s. Upright at rest reads up=(0,0,1).
 * Supply a fused gravity direction, not instantaneous acceleration during impact.
 * The neutral hip axis is local +y and knee axis local +x.
 * Outputs are hip, knee target angles (rad), measured from mechanical neutral.
 * Apply hardware-specific joint signs, centres and limits in the motor driver.
 * sg90_step returns 0 for a nonfinite sensor reading and holds the last command.
 */
#ifndef SG90_SELF_RIGHTING_POLICY_H
#define SG90_SELF_RIGHTING_POLICY_H
#include <math.h>

typedef struct {{
    float last[2];
    float previous[2];
}} sg90_state;

{constants}

static inline float sg90_clamp(float x, float low, float high) {{
    return fmaxf(low, fminf(high, x));
}}

static inline void sg90_dense(const float *x, int n, const float *weights,
                              const float *bias, float *out, int m, int nonlinear) {{
    for (int row = 0; row < m; ++row) {{
        float value = bias[row];
        for (int j = 0; j < n; ++j) value += weights[row*n+j] * x[j];
        out[row] = nonlinear ? tanhf(value) : value;
    }}
}}

static inline void sg90_forward(const float obs[{OBS_SIZE}], float result[2]) {{
    float z0[{h0}], z1[{h1}];
    sg90_dense(obs, {OBS_SIZE}, sg90_w0, sg90_b0, z0, {h0}, 1);
    sg90_dense(z0, {h0}, sg90_w1, sg90_b1, z1, {h1}, 1);
    sg90_dense(z1, {h1}, sg90_w2, sg90_b2, result, 2, 0);
}}

static inline void sg90_init(sg90_state *state, float hip_rad, float knee_rad) {{
    const float start[2] = {{hip_rad, knee_rad}};
    for (int i = 0; i < 2; ++i) {{
        state->last[i] = sg90_clamp(start[i] / {literal(LIMIT)}, -1.f, 1.f);
        state->previous[i] = state->last[i];
    }}
}}

static inline int sg90_step(sg90_state *state, const float up_body[3], const float gyro[3],
                            float output_rad[2]) {{
    float obs[10];
    for (int i = 0; i < 3; ++i) {{
        if (!isfinite(up_body[i]) || !isfinite(gyro[i])) {{
            for (int k = 0; k < 2; ++k) output_rad[k] = state->last[k] * {literal(LIMIT)};
            return 0;
        }}
        obs[i] = up_body[i];
        obs[i+3] = sg90_clamp(gyro[i]/10.f, -3.f, 3.f);
    }}
    obs[6] = state->last[0]; obs[7] = state->last[1];
    obs[8] = state->previous[0]; obs[9] = state->previous[1];
    float action[2];
    sg90_forward(obs, action);
    const float delta_max = {literal(SERVO_SPEED * CONTROL_DT / LIMIT)};
    for (int i = 0; i < 2; ++i) {{
        float delta = sg90_clamp(tanhf(action[i]) - state->last[i], -delta_max, delta_max);
        state->previous[i] = state->last[i];
        state->last[i] = sg90_clamp(state->last[i] + delta, -1.f, 1.f);
        output_rad[i] = state->last[i] * {literal(LIMIT)};
    }}
    return 1;
}}
#endif
"""


def verify(policy_path, header, compiler="cc"):
    actor = load_policy(policy_path)
    rng = np.random.default_rng(7150337)
    scalar = ctypes.c_float
    pair, triplet = ctypes.c_float * 2, ctypes.c_float * 3
    peak = 0.
    with tempfile.TemporaryDirectory(prefix="sg90-c-check-") as tmp:
        root = Path(tmp)
        (root / "policy.h").write_bytes(header.read_bytes())
        test = root / "wrapper.c"
        test.write_text(
            '#include "policy.h"\nstatic sg90_state state;\n'
            'void reset(float h, float k) { sg90_init(&state,h,k); }\n'
            'int step(const float *up, const float *g, float *out) { return sg90_step(&state,up,g,out); }\n'
        )
        lib = root / "wrapper.so"
        subprocess.run([compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", str(test), "-o", str(lib), "-lm"], check=True)
        check = ctypes.CDLL(str(lib))
        check.reset.argtypes = [scalar, scalar]
        check.reset.restype = None
        check.step.argtypes = [ctypes.POINTER(scalar)] * 3
        check.step.restype = ctypes.c_int
        from math import sin, cos
        q, v = np.zeros(9), np.zeros(8)
        out = pair()
        for _ in range(16):
            joints = rng.uniform(-LIMIT, LIMIT, size=2).astype(np.float32)
            check.reset(*joints)
            last = np.asarray(joints, dtype=float) / LIMIT
            previous = last.copy()
            quat = rng.normal(size=4); quat /= np.linalg.norm(quat)
            rate = np.zeros(3)
            for _ in range(128):
                # Integrate angular velocity in the body frame via quaternion products.
                rate = .83*rate + rng.normal(0., 9., size=3)
                mag = np.linalg.norm(rate)
                half = .5 * mag * CONTROL_DT
                a, v0 = quat[0], quat[1:]
                b, v1 = cos(half), rate * (sin(half)/mag if mag else 0.)
                quat = np.r_[a*b-v0@v1, a*v1 + b*v0 + np.cross(v0, v1)]
                quat /= np.linalg.norm(quat)
                q[3:7], v[3:6] = quat, rate
                obs = observations(q, v, last, previous)
                raw = actor(obs)
                previous, last = last, advance_command(last, raw)
                if not check.step(triplet(*obs[:3]), triplet(*rate), out):
                    raise AssertionError("C controller rejected a finite sample")
                peak = max(peak, float(np.max(np.abs(np.asarray(out) - target_angles(last)))))
            saved = np.array(out)
            if check.step(triplet(0., 0., 1.), triplet(float("nan"), 0., 0.), out) or not np.array_equal(saved, np.array(out)):
                raise AssertionError("Invalid IMU data must hold both commands")
    if peak > 1e-4:
        raise AssertionError(f"Recurrent C vs Python error {peak:.8g} rad exceeds 0.0001 rad.")
    print(f"2048 stateful 50 Hz steps matched. Maximum C vs Python error: {peak:.8g} rad ({np.rad2deg(peak):.6g} deg).")
    return peak


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--policy", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--verify", action="store_true", help="Compile with cc and compare 16 seeded IMU sequences.")
    cli.add_argument("--cc", default="cc")
    args = cli.parse_args()
    header = generate(args.policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(header)
    if args.verify:
        verify(args.policy, args.output, args.cc)


if __name__ == "__main__":
    main()
