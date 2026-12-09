"""Reopen the native SolidCraft assembly, solve the orthogonal hinges, and check every body pair."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CLI = os.getenv("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"
HINGES = ("Hip Y", "Knee X")
EXPECTED_BODIES = {"base", "middle_link", "top_link", "sole", "hip_lid", "knee_lid", "hip_blue_cap",
                   "knee_blue_cap", "tip_tread", "ballast", "hip_servo", "knee_servo", "hip_horn", "knee_horn"}
AXES = ([0., 1., 0.], [1., 0., 0.])
# No exemptions unless stated on the engineering drawing and supplied as measured limits.
DESIGNED_FITS = {}


def cmd(command, **params):
    return {"command": command, "params": params}


def inspect(source, commands, folder, tag):
    script = folder / (tag + "-commands.json")
    result = folder / (tag + "-raw.json")
    script.write_text(json.dumps({"commands": commands}))
    proc = subprocess.run([CLI, "run", str(script), "--in", str(source), "--results",
                           "--json-out", str(result)], text=True, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-3000:] or f"SolidCraft exited {proc.returncode}")
    rows = json.loads(result.read_text())
    if len(rows) != len(commands):
        raise RuntimeError(f"Expected {len(commands)} command results, found {len(rows)}")
    return rows


def solve_errors(result):
    return {k: result[k] for k in ("errors", "conflicts", "floating", "stopped_by_loop",
                                    "stopped_by_contact", "stopped_by_budget", "held") if result.get(k)}


def close(v, w, eps=1e-7):
    return len(v) == len(w) and all(abs(a-b) <= eps for a, b in zip(v, w))


def body_summary(measured):
    return {b["name"]: {"closed": b["closed"], "shells": b.get("kernel", {}).get("shells"),
                        "volume_mm3": b.get("volume_mm3"), "bbox": b.get("bbox")}
            for b in measured["bodies"]}


def sweep(args):
    poses = {"neutral": [(0, 0)], "quick": [(0, 0)] + list(product((-80, 80), repeat=2)),
             "full": list(product(range(-80, 81, 20), repeat=2))}[args.mode]
    commands = [cmd("joint.list"), cmd("inspect.measure")]
    for hip, knee in poses:
        commands.extend([cmd("joint.drive", joint=args.hinges[0], value=hip, quiet=True),
                         cmd("joint.drive", joint=args.hinges[1], value=knee, quiet=True),
                         cmd("joint.list"), cmd("inspect.interference")])
    with tempfile.TemporaryDirectory(prefix="sg90-joints-") as tmp:
        tmp = Path(tmp)
        original = args.assembly.read_bytes()
        copy = tmp / "saved-model.sc"
        copy.write_bytes(original)
        state, measurements, *rows = inspect(copy, commands, tmp, "native")
        step_data = None
        if args.step:
            step_data = body_summary(inspect(args.step.resolve(), [cmd("inspect.measure")], tmp, "step")[0])

    hinges = [j for j in state["joints"] if j["type"] == "revolute"]
    hinges_by_name = {j["name"]: j for j in hinges}
    bodies = body_summary(measurements)
    failures = []
    if tuple(args.hinges) == HINGES and set(bodies) != EXPECTED_BODIES:
        failures.append({"missing_bodies": sorted(EXPECTED_BODIES - set(bodies)),
                         "unexpected_bodies": sorted(set(bodies) - EXPECTED_BODIES)})
    if measurements["body_count"] != len(bodies):
        failures.append({"ambiguous_body_names": True})
    if len(hinges) != 2 or set(hinges_by_name) != set(args.hinges):
        failures.append({"unexpected_hinges": sorted(hinges_by_name)})
    if solve_errors(state):
        failures.append({"initial_solve": solve_errors(state)})
    for name, axis in zip(args.hinges, AXES):
        h = hinges_by_name.get(name)
        if not h:
            continue
        if h["suppressed"] or not close(h["frame_a"]["z"], axis) or not close(h["values"][0]["limits"], [-80, 80]) or h["values"][0]["unit"] != "deg":
            failures.append({"hinge_definition": name})
    for name, b in bodies.items():
        if not b["closed"] or b["shells"] != 1 or (b["volume_mm3"] or 0.) <= 0:
            failures.append({"invalid_solid": name})
    if step_data is not None:
        a = sorted(b["volume_mm3"] or 0. for b in bodies.values())
        b = sorted(b["volume_mm3"] or 0. for b in step_data.values())
        if (len(a) != len(b) or any(not s["closed"] or s["shells"] != 1 for s in step_data.values())
                or any(abs(v - w) > max(.05, .001 * v) for v, w in zip(a, b))):
            failures.append({"step_solid_or_volume_mismatch": [a, b]})

    overlaps = defaultdict(list)
    records = []
    pair_count = len(bodies) * (len(bodies) - 1) // 2
    for i, pose in enumerate(poses):
        d1, d2, jlist, check = rows[4*i:4*i+4]
        achieved = {j["name"]: j["values"][0]["value"] for j in jlist["joints"] if j["name"] in args.hinges}
        errors = [e for e in map(solve_errors, (d1, d2, jlist)) if e]
        if not close([achieved.get(n, -1000) for n in args.hinges], pose) or errors:
            failures.append({"pose_deg": pose, "solve_errors": errors, "achieved": achieved})
        complete = (check["checked"] == len(bodies) and check["pairs_excluded"] == 0
                    and not any(check[k] for k in ("budget_exceeded", "truncated", "skipped_pairs",
                                                   "pairs_not_checked", "unchecked"))
                    and check["pairs_candidate"] == check["pairs_cleared"] + check["pairs_intersected"]
                    and check["count"] == len(check["interferences"]))
        if not complete:
            failures.append({"pose_deg": pose, "incomplete_pair_check":
                             {k: check.get(k) for k in ("checked", "unchecked", "pairs_excluded",
                                                      "budget_exceeded", "truncated", "skipped_pairs")}})
        collisions = []
        for v in check["interferences"]:
            pair = tuple(sorted((v["a"], v["b"])))
            volume = v["volume_mm3"]
            allowed = DESIGNED_FITS.get(pair)
            intended = allowed is not None and allowed[0] <= volume <= allowed[1]
            overlaps[pair].append((list(pose), volume, intended))
            collisions.append({"bodies": list(pair), "mm3": round(volume, 6), "designed_fit": intended})
        records.append({"requested_deg": pose, "solved_deg": achieved, "checked_all_pairs": complete,
                        "candidate_pairs": check["pairs_candidate"], "clear_by_bounds": pair_count - check["pairs_candidate"],
                        "clear_by_mesh": check["pairs_cleared"], "exact_booleans": check["pairs_intersected"],
                        "intersections": collisions})
    summary = []
    for pair, hits in sorted(overlaps.items()):
        largest = max(hits, key=lambda entry: entry[1])
        summary.append({"bodies": pair, "poses": len(hits), "min_mm3": round(min(h[1] for h in hits), 6),
                        "max_mm3": round(largest[1], 6), "max_at_deg": largest[0],
                        "unexpected_poses": sum(not h[2] for h in hits)})
    if args.assembly.read_bytes() != original:
        failures.append({"model_changed_during_check": True})
    ok = not failures and not any(row["unexpected_poses"] for row in summary)
    report = {"assembly": args.assembly.name, "native_sha256": sha256(original).hexdigest(),
              "mode": args.mode, "pass": ok, "closed_solid_count": sum(b["closed"] for b in bodies.values()),
              "solids": bodies, "step_closed_solid_count": len(step_data) if step_data is not None else None,
              "step_sha256": sha256(args.step.read_bytes()).hexdigest() if args.step else None,
              "hinges": {name: {"frame_a": h["frame_a"], "limits_deg": h["values"][0]["limits"]}
                         for name, h in hinges_by_name.items()}, "body_pairs_per_pose": pair_count,
              "pose_count": len(poses), "checked_pose_pairs": sum(pair_count for row in records if row["checked_all_pairs"]),
              "failures": failures, "intersections_by_pair": summary, "poses": records}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(bodies)} bodies, {len(poses)} poses, {report['checked_pose_pairs']} checked pairs, pass={ok}")
    for row in summary:
        print(f"{row['bodies'][0]} / {row['bodies'][1]}: {row['poses']} poses; "
              f"max {row['max_mm3']} mm3 at {row['max_at_deg']}")
    for failure in failures[:6]:
        print(failure)
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("neutral", "quick", "full"), default="full")
    p.add_argument("--assembly", type=Path, default=HERE / "robot.sc")
    p.add_argument("--step", type=Path, help="Check STEP exchange solids and volumes against the native assembly")
    p.add_argument("--hinges", nargs=2, default=HINGES)
    p.add_argument("--output", type=Path, default=HERE / "verification.json")
    raise SystemExit(0 if sweep(p.parse_args()) else 1)
