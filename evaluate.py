"""Evaluate a deterministic NumPy actor in the native MuJoCo solver."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from shared import CONTROL_DT, LIMIT, advance_command, load_policy, observations, target_angles

HERE = Path(__file__).resolve().parent
DIRECTIONS = {"front": (1., 0.), "back": (-1., 0.), "left": (0., 1.), "right": (0., -1.)}
CASES = tuple(f"{kind}_{direction}" for kind in ("floor", "push") for direction in DIRECTIONS)
SECTOR_DEG = 45.
FORCE_RANGE = (0.75, 0.90)
ANGLE_LIMIT = 12.0
SPEED_LIMIT = 2.0  # rad/s, all three absolute link velocities
FALL_ANGLE = 70.0
HOLD = 1.0
PUSH_START = 1.0
PRE_HOLD = 0.4
PUSH_DURATION = 0.16


def zero_actor(obs):
    return np.zeros(2)


def angles_and_rates(model, data, body_ids):
    # Local +Z of each link in the world; an upside-down link gives 180 degrees.
    axes = data.xmat[body_ids].reshape(-1, 3, 3)[:, :, 2]
    angles = np.rad2deg(np.arccos(np.clip(axes[:, 2], -1., 1.)))
    velocity = np.empty(6)
    speeds = []
    for body in body_ids:
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        speeds.append(np.linalg.norm(velocity[:3]))
    return axes[0], angles, speeds


def contacts(model, data, ground, base):
    base_contact = upper_contact = False
    for c in data.contact:
        if c.dist > 0.0002 or ground not in (c.geom1, c.geom2):
            continue
        body = model.geom_bodyid[c.geom2 if c.geom1 == ground else c.geom1]
        base_contact |= body == base
        upper_contact |= body != base
    return bool(base_contact), bool(upper_contact)


def azimuth_error(axis, direction):
    length = np.linalg.norm(axis[:2])
    if length < 1e-4:
        return 180.
    return float(np.rad2deg(np.arccos(np.clip(axis[:2] @ direction / length, -1., 1.))))


def parameters(seed):
    rng = np.random.default_rng(seed)
    return {
        "friction_scale": float(rng.uniform(0.92, 1.08)),
        "hip_deg": float(rng.uniform(-3., 3.)),
        "knee_deg": float(rng.uniform(-3., 3.)),
        "push_newtons": float(rng.uniform(*FORCE_RANGE)),
    }


def initialize(model, data, floor, direction, p, substeps):
    model.geom_friction[:, 0] *= p["friction_scale"]
    mujoco.mj_resetData(model, data)
    joints = np.deg2rad([p["hip_deg"], p["knee_deg"]])
    data.qpos[7:] = joints
    data.ctrl[:] = joints
    if floor:
        data.qpos[2] = max(model.geom("foot_plate").size[:2]) + .02
        # Rotating world +z into the target horizontal direction uses z cross d.
        axis = np.array([-direction[1], direction[0], 0.])
        mujoco.mju_axisAngle2Quat(data.qpos[3:7], axis, np.pi / 2)
    mujoco.mj_forward(model, data)
    mujoco.mj_step(model, data, nstep=25 * substeps)
    mujoco.mj_forward(model, data)
    return joints / LIMIT


def evaluate_trial(model_path, policy, case, seed, horizon, keep_trace):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if model.nq != 9 or model.nv != 8 or model.nu != 2 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a free root and two actuated hinge joints.")
    if not np.isclose(model.joint("hip").axis @ model.joint("knee").axis, 0.):
        raise ValueError("Expected perpendicular hip and knee hinge axes at the reference pose.")
    substeps = round(CONTROL_DT / model.opt.timestep)
    if not np.isclose(substeps * model.opt.timestep, CONTROL_DT):
        raise ValueError("Physics timestep must evenly divide the policy timestep.")
    p = parameters(seed)
    kind, direction_name = case.split("_")
    floor = kind == "floor"
    direction = np.array(DIRECTIONS[direction_name])
    previous = initialize(model, data, floor, direction, p, substeps)
    last = previous.copy()
    body_ids = np.array([model.body(name).id for name in ("base", "middle", "top")])
    base, _, upper = body_ids
    ground = model.geom("ground").id
    head = model.site("head_tip").id
    push_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "push_point")
    initial_state = data.qpos.copy().tolist()
    initial_velocity = data.qvel.copy().tolist()
    initial_tip = float(data.site_xpos[head, 2])
    axis, initial_angles, _ = angles_and_rates(model, data, body_ids)
    on_base, on_upper = contacts(model, data, ground, base)
    initial_upper_contact = on_upper
    initial_ground = on_base or on_upper
    initial_azimuth = azimuth_error(axis, direction)
    floor_start = bool(on_upper and initial_angles[0] >= FALL_ANGLE and initial_azimuth <= SECTOR_DEG)
    continuous = best_hold = 0.
    first_fall = 0. if floor and floor_start else None
    verified_fall_tilt = float(initial_angles[0]) if first_fall is not None else None
    verified_fall_azimuth = initial_azimuth if first_fall is not None else None
    first_recovery = None
    prequalified = floor_start if floor else False
    max_tilt = float(initial_angles[0]) if floor else 0.
    any_side_fall = first_fall is not None
    trace = {"t": [], "qpos": [], "qvel": [], "cmd": [], "force_xy_N": [], "ground": []}
    warmup_steps = round(PUSH_START / CONTROL_DT)
    push_steps = round(PUSH_DURATION / CONTROL_DT)
    nsteps = round(horizon / CONTROL_DT) + (0 if floor else warmup_steps + push_steps)

    def save(t, force_xy, contact_pair):
        if keep_trace:
            trace["t"].append(t)
            trace["qpos"].append(data.qpos.copy())
            trace["qvel"].append(data.qvel.copy())
            trace["cmd"].append(last.copy())
            trace["force_xy_N"].append(force_xy.copy())
            trace["ground"].append(contact_pair)

    save(0., np.zeros(2), (on_base, on_upper))
    for step in range(nsteps):
        if not floor and step == warmup_steps:
            prequalified = continuous >= PRE_HOLD - 1e-9
            continuous = 0.
        pulse = not floor and prequalified and warmup_steps <= step < warmup_steps + push_steps
        force_xy = direction * (p["push_newtons"] if pulse else 0.)
        data.xfrc_applied[upper, :2] = force_xy
        obs = observations(data.qpos, data.qvel, last, previous)
        previous, last = last, advance_command(last, policy(obs))
        data.ctrl[:] = target_angles(last)
        if pulse and push_site >= 0:
            force = np.r_[force_xy, 0.]
            for _ in range(substeps):
                mujoco.mj_forward(model, data)
                offset = data.site_xpos[push_site] - data.xipos[upper]
                data.xfrc_applied[upper, 3:] = np.cross(offset, force)
                mujoco.mj_step(model, data)
        else:
            data.xfrc_applied[upper, 3:] = 0.
            mujoco.mj_step(model, data, nstep=substeps)
        mujoco.mj_forward(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise FloatingPointError(f"Nonfinite simulation for {case} with seed {seed}")
        t = (step + 1) * CONTROL_DT
        axis, angles, rates = angles_and_rates(model, data, body_ids)
        on_base, on_upper = contacts(model, data, ground, base)
        stable = on_base and np.max(angles) <= ANGLE_LIMIT and max(rates) <= SPEED_LIMIT
        if floor or (prequalified and step >= warmup_steps):
            max_tilt = max(max_tilt, float(angles[0]))
            if on_upper and angles[0] >= FALL_ANGLE:
                any_side_fall = True
                error = azimuth_error(axis, direction)
                if first_fall is None and error <= SECTOR_DEG:
                    first_fall = t
                    verified_fall_tilt, verified_fall_azimuth = float(angles[0]), error
        if not floor and step < warmup_steps:
            continuous = continuous + CONTROL_DT if stable else 0.
        elif first_fall is not None and (floor or step >= warmup_steps + push_steps):
            continuous = continuous + CONTROL_DT if stable else 0.
            best_hold = max(best_hold, continuous)
            if first_recovery is None and continuous >= HOLD - 1e-9:
                first_recovery = t
        else:
            continuous = 0.
        save(t, force_xy, (on_base, on_upper))

    if np.any(data.warning.number):
        raise FloatingPointError(f"MuJoCo solver warnings during {case}/{seed}: {data.warning.number}")
    if not prequalified:
        status = "invalid_floor_start" if floor else "unstable_before_push"
    elif first_fall is None:
        status = "fell_outside_target_sector" if any_side_fall else "no_confirmed_grounded_fall"
    elif first_recovery is None:
        status = "did_not_recover"
    elif continuous < HOLD - 1e-9:
        status = "recovered_then_lost_hold"
    else:
        status = "success"
    result = {
        "case": case, "seed": seed, "outcome": status, "world_direction_xy": direction.tolist(),
        "initial_qpos_xyz_wxyz_hip_knee": initial_state, "initial_qvel": initial_velocity,
        "initial_base_height_m": initial_state[2], "initial_tip_height_m": initial_tip,
        "initial_link_tilts_deg": initial_angles.tolist(), "initial_base_deg": float(initial_angles[0]),
        "initial_ground_contact": initial_ground, "initial_upper_ground_contact": initial_upper_contact,
        "qualified_start": prequalified, "push_N": round(p["push_newtons"], 4) if not floor and prequalified else 0.,
        "max_base_tilt_deg": round(max_tilt, 2), "fall_base_tilt_deg": verified_fall_tilt,
        "fall_direction_error_deg": verified_fall_azimuth, "fall_s": first_fall,
        "completed_hold_s": first_recovery,
        "fall_to_held_stand_s": round(first_recovery - first_fall, 3) if first_recovery is not None else None,
        "max_hold_s": round(best_hold, 3), "final_hold_s": round(continuous, 3),
    }
    return result, {k: np.asarray(v) for k, v in trace.items()} if keep_trace else None


def summarize(records):
    def stats(rows):
        valid = [r for r in rows if r["qualified_start"]]
        fallen = [r for r in valid if r["fall_s"] is not None]
        successes = [r for r in fallen if r["outcome"] == "success"]
        times = [r["fall_to_held_stand_s"] for r in successes]
        return {"trials": len(rows), "qualified_starts": len(valid), "actual_falls": len(fallen),
                "successes": len(successes), "success_rate_all": len(successes) / len(rows) if rows else None,
                "success_rate_given_fall": len(successes) / len(fallen) if fallen else None,
                "median_fall_to_held_stand_s": float(np.median(times)) if times else None}
    return {case: stats([r for r in records if r["case"] == case]) for case in CASES}


def rendering_model(model_path):
    """Attach SolidCraft solids at their assembly datums on a render-only model."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    cad = Path(model_path).resolve().parent / "cad"
    parts = {"foot": ("base", ".20 .27 .32 1"), "middle": ("middle", ".72 .81 .84 1"),
             "top": ("top", ".94 .50 .16 1")}
    files = {part: cad / f"{part}.stl" for part in parts}
    if not all(path.is_file() for path in files.values()):
        return model
    neutral = mujoco.MjData(model)
    mujoco.mj_forward(model, neutral)
    root = ET.parse(model_path).getroot()
    assets, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(assets, "texture", name="sky", type="skybox", builtin="gradient", width="64", height="256",
                  rgb1=".22 .30 .35", rgb2=".47 .55 .59")
    ET.SubElement(assets, "texture", name="floor_tex", type="2d", builtin="checker",
                  rgb1=".47 .54 .57", rgb2=".51 .58 .61", width="128", height="128")
    ET.SubElement(assets, "material", name="floor_mat", texture="floor_tex", texrepeat="16 16",
                  texuniform="true", reflectance=".03")
    floor = world.find("geom[@name='ground']")
    floor.attrib.pop("rgba", None)
    floor.set("material", "floor_mat")
    bodies = {b.get("name"): b for b in world.iter("body")}
    for part, (body_name, color) in parts.items():
        body = bodies[body_name]
        # Independent STL files retain their common world-mm coordinates, while
        # mesh geoms follow each moving body. Neutral origins are z=4/44/94 mm.
        offset = -neutral.body(body_name).xpos
        for geom in list(body.findall("geom")):
            body.remove(geom)
        ET.SubElement(assets, "mesh", name=part+"_cad", file=files[part].name, scale=".001 .001 .001")
        ET.SubElement(body, "geom", type="mesh", name=part+"_cad", mesh=part+"_cad",
                      pos=" ".join(map(str, offset)), rgba=color, contype="0", conaffinity="0", mass="0")
    # SG90 envelope and horn dimensions match cad/build.py; the housings follow
    # the parent links and the white horns follow the output links.
    for host, child, axis in (("base", "middle", "y"), ("middle", "top", "x")):
        is_y = axis == "y"
        center = "0 -.00135 .0343" if is_y else "-.00135 0 .0443"
        size = ".0061 .01115 .0115" if is_y else ".01115 .0061 .0115"
        ear_pos = "0 .0063 .0343" if is_y else ".0063 0 .0443"
        ear_size = ".0058 .001 .0161" if is_y else ".001 .0058 .0161"
        for pos, half_size in ((center,size), (ear_pos,ear_size)):
            ET.SubElement(bodies[host], "geom", type="box", pos=pos, size=half_size,
                          rgba=".08 .36 .72 1", mass="0", contype="0", conaffinity="0")
        hub = "0 .009 .04 0 .012 .04" if is_y else ".009 0 .05 .012 0 .05"
        ET.SubElement(bodies[host], "geom", type="cylinder", fromto=hub, size=".00475",
                      rgba=".10 .43 .81 1", mass="0", contype="0", conaffinity="0")
        horn_pos = "0 .01515 0" if is_y else ".01515 0 0"
        horn_size = ".00245 .00095 .01235" if is_y else ".00095 .00245 .01235"
        ET.SubElement(bodies[child], "geom", type="box", pos=horn_pos, size=horn_size,
                      rgba=".94 .93 .85 1", mass="0", contype="0", conaffinity="0")
    mesh_bytes = {path.name: path.read_bytes() for path in files.values()}
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=mesh_bytes)


def write_video(path, model_path, traces, results, first_seed, names, fps=25):
    from PIL import Image, ImageDraw, ImageFont
    model = rendering_model(model_path)
    data = mujoco.MjData(model)
    width, height = 640, 384
    view = mujoco.MjvCamera()
    view.elevation, view.distance = -18., 0.32
    panel_names = list(names)
    canvas_size = (width * len(panel_names), height + 104)
    try:
        heading = ImageFont.truetype("Arial.ttf", 21)
        label = ImageFont.truetype("Arial.ttf", 16)
    except OSError:
        heading = ImageFont.load_default(size=21)
        label = ImageFont.load_default(size=16)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s:v", f"{canvas_size[0]}x{canvas_size[1]}", "-framerate", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=height, width=width) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for case in CASES:
            first = traces[(panel_names[0], case, first_seed)]
            for t in np.arange(0, first["t"][-1] + 0.00001, 1 / fps):
                frame = Image.new("RGB", canvas_size, (24, 32, 36))
                draw = ImageDraw.Draw(frame)
                for panel, name in enumerate(panel_names):
                    key = name, case, first_seed
                    tr, r = traces[key], results[key]
                    ix = min(len(tr["t"]) - 1, round(t / CONTROL_DT))
                    data.qpos[:] = tr["qpos"][ix]
                    mujoco.mj_forward(model, data)
                    view.azimuth = 80. if case.endswith(("front","back")) else -10.
                    view.lookat[:] = (data.qpos[0], data.qpos[1], 0.064)
                    renderer.update_scene(data, camera=view)
                    x = panel * width
                    frame.paste(Image.fromarray(renderer.render()), (x, 61))
                    title = "Trained policy" if name == "policy" else "Neutral servos"
                    draw.text((x + 13, 6), title + "   |   " + case.replace("_", " "), fill="white", font=heading)
                    tilt = np.rad2deg(np.arccos(np.clip(data.body("base").xmat.reshape(3, 3)[2, 2], -1., 1.)))
                    draw.text((x + 14, 34), f"t {t:4.2f} s     base tilt {tilt:4.0f} deg", fill="#b9d1d8", font=label)
                    if t >= tr["t"][-1] - 0.35:
                        state = "Outcome: " + r["outcome"].replace("_", " ")
                    elif np.any(tr["force_xy_N"][ix]):
                        state = f"External push {np.linalg.norm(tr['force_xy_N'][ix]):.2f} N"
                    elif r["completed_hold_s"] is not None and t >= r["completed_hold_s"]:
                        state = "First upright hold completed"
                    elif r["fall_s"] is not None and t >= r["fall_s"]:
                        state = "Grounded fall verified"
                    else:
                        state = "Standing test"
                    draw.text((x + 14, 66 + height), state, fill="#ffcc79", font=label)
                ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("ffmpeg could not encode the evaluation video")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, help="Portable trained actor NPZ; omit for baseline only.")
    parser.add_argument("--model", type=Path, default=HERE / "robot.xml")
    parser.add_argument("--json", "--output", type=Path, default=HERE / "results/evaluation.json")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--trajectories", type=Path, help="Optional compressed NPZ with state, command and push histories.")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--trials", type=int, default=8, help="Paired seeds per case and controller.")
    parser.add_argument("--horizon", type=float, default=6., help="Recovery window in seconds after the start/pulse.")
    args = parser.parse_args()
    if args.trials < 1 or args.horizon < HOLD or args.seed < 0:
        parser.error("Provide positive trial count, a nonnegative seed and a horizon at least one second long.")
    model_digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    policy_digest = hashlib.sha256(args.policy.read_bytes()).hexdigest() if args.policy else None
    controllers = {}
    if args.policy:
        controllers["policy"] = load_policy(args.policy)
    controllers["zero"] = zero_actor
    details, traces, results = {}, {}, {}
    for name, actor in controllers.items():
        details[name] = []
        for case in CASES:
            for seed in range(args.seed, args.seed + args.trials):
                keep = bool(args.trajectories or (args.video and seed == args.seed))
                row, trace = evaluate_trial(args.model, actor, case, seed, args.horizon, keep)
                details[name].append(row)
                key = name, case, seed
                results[key] = row
                if keep:
                    traces[key] = trace
    summary = {k: summarize(v) for k, v in details.items()}
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != model_digest:
        raise RuntimeError("Robot model changed while evaluating, rerun with a fixed model.")
    if args.policy and hashlib.sha256(args.policy.read_bytes()).hexdigest() != policy_digest:
        raise RuntimeError("Policy changed while evaluating, use a fixed checkpoint.")
    report = {
        "native_mujoco_version": mujoco.__version__, "control_dt_s": CONTROL_DT,
        "model_sha256": model_digest, "policy_sha256": policy_digest,
        "setup": {"seeds": [args.seed, args.seed + args.trials - 1], "recovery_window_s": args.horizon,
                  "floor_settle_s": 0.5, "push_start_s": PUSH_START, "push_duration_s": PUSH_DURATION,
                  "push_N_range": list(FORCE_RANGE), "world_xy": "x forward, y left",
                  "max_direction_error_deg": SECTOR_DEG, "grounded_fall": "A middle/top link touches the floor and the base tilts into the requested direction.", "friction_multiplier_range": [0.92, 1.08],
                  "fall_base_abs_deg": FALL_ANGLE, "pre_push_stable_s": PRE_HOLD, "hold_s": HOLD,
                  "upright_max_each_link_abs_deg": ANGLE_LIMIT, "upright_max_each_link_speed_rad_s": SPEED_LIMIT,
                  "success": "Genuine fall, recovery with ground contact and continuous upright hold through the final second."},
        "all_trials_confirmed_fall_in_requested_direction": {
            name: all(v["actual_falls"] == v["trials"] for v in cases.values()) for name, cases in summary.items()
        },
        "summary": summary, "episodes": details,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    if args.trajectories:
        args.trajectories.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.trajectories, **{
            f"{name}_{case}_{seed}_{k}": value for (name, case, seed), trace in traces.items() for k, value in trace.items()
        })
    if args.video:
        write_video(args.video, args.model, traces, results, args.seed, controllers)


if __name__ == "__main__":
    main()
