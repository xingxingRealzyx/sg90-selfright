"""Inspect the saved SolidCraft B-rep and sample both revolute joints."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

from build import CLI, HERE, PARTS, command


def main():
    parts = (*PARTS, "ballast")
    poses = list(product([-80, -40, 0, 40, 80], repeat=2))
    checks = [command("joint.list"), command("inspect.measure")]
    checks.extend(command("model.faces", body=p) for p in parts)
    for hip, knee in poses:
        checks.extend([command("joint.drive", joint="hip", value=hip, quiet=True),
                       command("joint.drive", joint="knee", value=knee, quiet=True),
                       command("inspect.interference")])
    with tempfile.TemporaryDirectory(prefix="sg90-check-") as tmp:
        script = Path(tmp) / "checks.json"
        output = Path(tmp) / "results.json"
        script.write_text(json.dumps({"commands":checks}))
        subprocess.run([CLI,"run",str(script),"--in",str(HERE/"assembly.sc"),
                        "--results","--json-out",str(output)], check=True, stdout=subprocess.DEVNULL)
        results = json.loads(output.read_text())

    joint_state, measurements, *remaining = results
    assert not (joint_state["conflicts"] or joint_state["errors"] or joint_state["floating"])
    hinges = {j["name"]: j for j in joint_state["joints"] if j["type"] == "revolute"}
    for joint, axis, height in (("hip",[0,1,0],44),("knee",[1,0,0],94)):
        j = hinges[joint]
        assert j["frame_a"] == {"origin":[0,0,height],"z":axis}
        assert j["values"][0]["limits"] == [-80,80]
    assert len(measurements["bodies"]) == 8
    assert all(b["closed"] and b["kernel"]["shells"] == 1 for b in measurements["bodies"])
    parts_data = {b["name"]: {k:b[k] for k in ("volume_mm3","mass_g","center_of_mass","bbox")}
                  for b in measurements["bodies"] if b["name"] in parts}
    assert parts_data["foot"]["bbox"] == {"min":[-28,-28,0],"max":[28,28,55.5]}
    # Native kernel cylindrical face counts, independent of the feature construction.
    expected = {"foot":{0.825:4,1.05:2}, "middle":{1.05:2,2.9:1,1.15:1},
                "top":{2.9:1,1.15:2}, "ballast":{1.10:4}}
    for p, data in zip(parts, remaining[:len(parts)]):
        counts = Counter(round(f["cylinder"]["radius"],3) for f in data["faces"] if f.get("cylinder"))
        for r, n in expected[p].items():
            assert counts[r] == n, (p,r,n,counts)
    commands = remaining[len(parts):]
    for i, pose in enumerate(poses):
        a, b, interference = commands[3*i:3*i+3]
        assert [a["values"][0]["value"],b["values"][0]["value"]] == list(pose)
        assert not any(d["errors"] or d["conflicts"] for d in (a,b))
        assert interference["checked"] == 8
        assert not (interference["count"] or interference["unchecked"] or
                    interference["pairs_not_checked"] or interference["truncated"])
    summary = {"closed_single_shell_solids":8, "hinges":{
        n: {"origin_mm":j["frame_a"]["origin"],"axis":j["frame_a"]["z"],
            "limits_deg":j["values"][0]["limits"]} for n,j in hinges.items()},
        "checked_poses_deg":poses,"overlap_pairs":0,"unchecked_pairs":0,"parts":parts_data}
    (HERE/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Reopened the assembly. Verified eight closed solids, hole faces, axes, limits and 25 pose pairs.")


if __name__ == "__main__":
    main()
