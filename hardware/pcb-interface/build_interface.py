"""Build a separate, editable electronics-fit revision from the frozen SG90 assembly."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[1] / "industrial-design" / "integrated"
sys.path.insert(0, str(ORIGINAL))
import build as robot
from battery_tray import build_battery_parts, rounded, SOLE_DROP, TRAY, WEIGHT, CELL

cmd = robot.cmd
PCB, HEIGHT, PAD = "pcb_32x26", "component_height_limit", "insulating_mount"
EXTRA = (TRAY, CELL, PCB, HEIGHT, PAD)


def electronics():
    parts = build_battery_parts()
    parts[PCB] = rounded(PCB, "FR4 board profile",32,26,2,(0,0),4.5,5.5,"new")
    parts[PAD] = rounded(PAD, "Installed insulating mounting layer",32,26,2,(0,0),4.0,4.5,"new")
    parts[HEIGHT] = rounded(HEIGHT, "Perimeter 1.60 mm",32,26,2,(0,0),5.5,7.1,"new")
    parts[HEIGHT] += [
        robot.frame.box(HEIGHT, "Middle H1.80", [-13,-10,7.0],[13,10,7.3],"join"),
        robot.frame.box(HEIGHT, "Centre H4.50", [-9,-6,7.2],[9,6,10],"join"),
        robot.frame.box(HEIGHT, "Rear lead keepout",[-3,-13.1,5.45],[3,-5,10.05],"cut"),
    ]
    for key,col,opacity in [(PCB,"#206B56",1),(PAD,"#C6B78D",1),(HEIGHT,"#DD9D42",.5)]:
        parts[key].append(cmd("appearance.assign",bodies=[key],color=col,opacity=opacity))
    return parts


def build():
    parts = electronics()
    # Re-use the original structural timeline, replacing only its four-hole steel plate.
    # Body names must match throughout the original assembly and rigid groups.
    replacement = parts.pop(WEIGHT)
    for action in replacement:
        params=action["params"]
        if params.get("body_name")==WEIGHT: params["body_name"]="ballast"
        for field in ("targets","bodies"):
            if field in params: params[field]=["ballast" if b==WEIGHT else b for b in params[field]]
    original_base_builder = robot.build_base
    def full_base():
        base=original_base_builder()
        base["ballast"]=replacement
        base["sole"].append(cmd("solid.move",bodies=["sole"],translate=[0,0,-SOLE_DROP]))
        return {**base,**parts}
    robot.build_base=full_base
    try:
        actions=robot.make_assembly()
    finally:
        robot.build_base=original_base_builder
    actions[0]["params"]["values"].update(project="SG90 PCB and pouch interface",revision="E1",
        description="Dimensions in mm, original foot datum Z=0. New floor Z=-8.8. Purchased cell and populated PCB shown by mechanical envelopes.")
    ground=next(i for i,a in enumerate(actions) if a["command"]=="occurrence.ground")
    actions[ground:ground]=[cmd("component.from_bodies",bodies=[part]) for part in EXTRA]
    group=next(a for a in actions if a["command"]=="joint.rigid_group" and "base:1" in a["params"]["occurrences"])
    group["params"]["occurrences"].extend(name+":1" for name in EXTRA)
    with tempfile.TemporaryDirectory(prefix="sg90-pocket-") as tmp:
        folder=Path(tmp)
        robot.run(actions,folder,save=HERE/"electronics-fit.sc",step=HERE/"electronics-fit.step")
        rows=robot.run([cmd("joint.list"),cmd("inspect.measure"),cmd("inspect.interference")],
                       folder,source=HERE/"electronics-fit.sc")
        joints,measure,check=rows
        bodies=measure["bodies"]
        if len(bodies)!=19 or not all(b["closed"] and b["kernel"]["shells"]==1 for b in bodies):
            raise ValueError("Assembly solid or shell count mismatch")
        report={"solid_count":len(bodies),"overlaps":check["interferences"],"unchecked":check["unchecked"],
                "pairs_not_checked":check["pairs_not_checked"],"grounded":not any(joints.get(k) for k in ("floating","errors","conflicts")),
                "bounds_mm":{b["name"]:b["bbox"] for b in bodies if b["name"] in [*EXTRA,"ballast","sole"]}}
        (HERE/"assembly-check.json").write_text(json.dumps(report,indent=2)+"\n")
        if check["count"] or check["unchecked"] or check["pairs_not_checked"] or not report["grounded"]:
            raise ValueError(f"Assembly requires review: {check['interferences']}")


if __name__=="__main__":
    build()
