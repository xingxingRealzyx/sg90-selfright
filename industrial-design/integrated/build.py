"""Rebuild the integrated, serviceable porcelain assembly with native SolidCraft features."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from base import build_base, frame
from moving_links import build_links
from servo_joint import build_joint


HERE = Path(__file__).resolve().parent
CLI = frame.CLI
cmd = frame.command
CAMERA = {"target":[0,0,70], "yaw":-2.30, "pitch":.18, "distance":232, "fov":0}
STUDIO = "Porcelain - studio"
# Each entry is one physical part at its material and colour.
PARTS = {
    "base": "porcelain", "middle_link": "porcelain", "top_link": "porcelain",
    "hip_lid": "porcelain", "knee_lid": "porcelain",
    "hip_blue_cap": "cobalt", "knee_blue_cap": "cobalt",
    "sole": "graphite", "tip_tread": "graphite",
    "ballast": "steel", "hip_horn": "horn", "knee_horn": "horn",
    "hip_servo": "servo", "knee_servo": "servo",
}
FINISH = {
    "porcelain": ("PETG", "#F3EDE1", 1.27, .46),
    "cobalt": ("PETG", "#265BBB", 1.27, .40),
    "graphite": ("TPU", "#3B3B39", 1.21, .76),
    "steel": ("steel", "#8B9295", 7.85, .39),
    "horn": ("nylon", "#EEEDE3", 1.14, .55),
    "servo": ("servo envelope", "#3564B0", 1.2, .36),
}
GROUPS = [
    ["base", "sole", "ballast", "hip_lid", "hip_servo"],
    ["middle_link", "hip_horn", "hip_blue_cap", "knee_lid", "knee_servo"],
    ["top_link", "knee_horn", "knee_blue_cap", "tip_tread"],
]


def run(commands, work, source=None, save=None, step=None):
    script, results = work / "actions.json", work / "results.json"
    script.write_text(json.dumps({"commands":commands}))
    call=[CLI, "run", str(script)]
    if source:
        call.extend(["--in", str(source)])
    if save:
        call.extend(["--save", str(save)])
    if step:
        call.extend(["--out", str(step)])
    subprocess.run([*call, "--results", "--json-out", str(results)], check=True, stdout=subprocess.DEVNULL)
    return json.loads(results.read_text())


def make_assembly():
    shapes = {**build_base(), **build_joint("hip","Y",44), **build_joint("knee","X",94), **build_links()}
    actions = [cmd("document.metadata.set", values={
        "project":"SG90 - Porcelain", "revision":"Integrated 1",
        "description":"Self-righting rod. Integrated PETG housings, two orthogonal SG90s and TPU contact surfaces."})]
    for features in shapes.values():
        actions.extend(features)
    for body, housing in (("base","hip_housing"),("middle_link","knee_housing")):
        actions.append(cmd("solid.combine", name=body+" integral motor carrier", target=body,
                           tools=[housing],operation="join",keep_tools=False))
    actions.append(frame.box("base","Motor lead into foot cavity",[-2.0,-12.30,7.45],[2.0,-6.0,26.0],"cut"))
    for finish, (material, color, density, roughness) in FINISH.items():
        bodies = [name for name, f in PARTS.items() if f == finish]
        actions.extend([
            cmd("material.create", name=finish+" "+material, color=color, density_g_cm3=density),
            cmd("material.assign", bodies=bodies, material=finish+" "+material),
            cmd("appearance.assign", bodies=bodies, color=color,
                pbr={"roughness":roughness,"metallic":.83 if finish=="steel" else 0,"dielectric_ior":1.5}),
        ])
    for part in PARTS:
        actions.append(cmd("component.from_bodies",bodies=[part]))
    actions.append(cmd("occurrence.ground",occurrence="base:1",grounded=True))
    for group in GROUPS:
        actions.append(cmd("joint.rigid_group",occurrences=[name+":1" for name in group]))
    for joint,parent,child,z,axis in (("Hip Y","base","middle_link",44,[0,1,0]),
                                       ("Knee X","middle_link","top_link",94,[1,0,0])):
        actions.append(cmd("joint.as_built",name=joint,type="revolute",a=parent+":1",b=child+":1",
                           at={"occurrence":parent+":1","point":[0,0,z],"z":axis},limits=[[-80,80]]))
    actions.extend([
        cmd("view.save",name="Porcelain front",camera=CAMERA),
        cmd("view.save",name="Rear service lids",camera={**CAMERA,"yaw":.82}),
        cmd("render.settings.set",name=STUDIO,set={"camera":CAMERA,"width":880,"height":940,
            "background":[231,229,224],"environment_intensity":1,
            "job":{"method":"gpu_path","options":{"samples":180,"denoise":True,"max_depth":5}}}),
    ])
    return actions


def render(source, dest):
    subprocess.run([CLI,"render",str(source),"--setup",STUDIO,"--out",str(dest),"--overwrite"],
                   check=True,stdout=subprocess.DEVNULL)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--skip-renders", action="store_true")
    args=parser.parse_args()
    sc=HERE/"robot.sc"
    with tempfile.TemporaryDirectory(prefix="sg90-porcelain-") as folder:
        work=Path(folder)
        if not args.render_only:
            bare=work/"model.sc"
            run(make_assembly(),work,save=bare)
            settings={"id":"NATIVE-STUDIO-011","name":STUDIO}
            revision=run([cmd("render.preset.resolve",**settings)],work,source=bare)[0]["revision"]
            ground={"id":"studio_floor","center_mm":[0,0,-.12],"half_u_mm":[3200,0,0],
                    "half_v_mm":[0,3200,0],"reflectance_linear":[.58,.57,.55]}
            run([cmd("render.preset.apply",expected_revision=revision,replace_lighting_and_environment=True,
                     replace_stage=True,**settings),
                 cmd("render.settings.set",name=STUDIO,set={"stage":[ground],"exposure_ev":.2})],
                work,source=bare,save=work/"robot.sc",step=work/"robot.step")
            shutil.copy2(work/"robot.sc",sc)
            shutil.copy2(work/"robot.step",HERE/"robot.step")
            raw=HERE/"stl-native"
            raw.mkdir(exist_ok=True)
            manifest=[]
            export=[]
            for part,finish in PARTS.items():
                if finish not in ("graphite","porcelain","cobalt"):
                    continue
                export.append(cmd("file.export",bodies=[part],path=str(raw/(part+".stl")),format="stl"))
                manifest.append({"name":part,"material":FINISH[finish][0],"quantity":1,"finish":finish})
            run(export,work,source=sc)
            (raw/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        if not args.skip_renders:
            render(sc,HERE/"upright.png")
            drive=[cmd("joint.drive",joint="Hip Y",value=36),cmd("joint.drive",joint="Knee X",value=-38)]
            measured=run(drive+[cmd("inspect.measure")],work,source=sc)[-1]
            boxes=[p["bbox"] for p in measured["bodies"]]
            target=[(min(b["min"][i] for b in boxes)+max(b["max"][i] for b in boxes))/2 for i in range(3)]
            folded=work/"bent.sc"
            run(drive+[cmd("render.settings.set",name=STUDIO,set={"camera":{**CAMERA,"target":target,"yaw":-2.6,"distance":232}})],
                work,source=sc,save=folded)
            render(folded,HERE/"bent.png")


if __name__ == "__main__":
    main()
