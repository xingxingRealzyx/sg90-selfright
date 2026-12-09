"""Rebuild the editable SolidCraft assembly and individual printable solids (mm)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
CLI = os.environ.get("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"
PARTS = ("foot", "middle", "top")
ACCESSORIES = ("sg90_hip", "sg90_knee", "horn_hip", "horn_knee")


def command(kind, **params):
    return {"command": kind, "params": params}


def primitive(shape, name, part, operation, **geometry):
    destination = {"body_name": part} if operation == "new" else {"targets": [part]}
    return command("solid." + shape, name=name, operation=operation, **destination, **geometry)


def box(part, label, lo, hi, op="join"):
    lengths = [round(b - a, 5) for a, b in zip(lo, hi)]
    return primitive("box", label, part, op, corner=lo, length=lengths[0], width=lengths[1], height=lengths[2])


def cyl(part, label, at, radius, length, axis=(0, 1, 0), op="cut"):
    return primitive("cylinder", label, part, op, base=at, radius=radius, height=length, axis=axis)


def local_box(p, label, side, x0, x1, v0, v1, z0, z1, op="join"):
    y0, y1 = sorted([side * v0, side * v1])
    return box(p, label, [x0, y0, z0], [x1, y1, z1], op)


def cross_hole(p, label, z, radius, x=0):
    return cyl(p, label, [x, -25, z], radius, 50)

def quarter_turn(features):
    """Rotate a set of primitive features 90 degrees about Z; -Y becomes +X."""
    for item in features:
        geom = item["params"]
        if item["command"] == "solid.box":
            x, y, z = geom["corner"]
            geom["corner"] = [-y - geom["width"], x, z]
            geom["length"], geom["width"] = geom["width"], geom["length"]
        elif item["command"] == "solid.cylinder":
            for key in ("base", "axis"):
                x, y, z = geom[key]
                geom[key] = [-y, x, z]
        else:
            raise ValueError(item["command"])
    return features


def receiver(p, side, axis_z):
    # Case 23 x 12.2 mm in the XZ aperture; the original two ears rest at v=5.3.
    z = axis_z
    return [
        local_box(p, "Servo receiver", side, -9.5, 9.5, 2.6, 5.3, z - 23, z + 11.5),
        local_box(p, "Case clearance", side, -6.55, 6.55, -25, 25, z - 17.65, z + 6.25, "cut"),
        cross_hole(p, "Lower ear screw", z - 19.45, 1.05),
        cross_hole(p, "Upper ear screw", z + 8.05, 1.05),
    ]


def drive_paddle(p, side, z):
    # Captures a double-arm plastic horn; the centre hole gives access to the stock screw.
    v0, v1 = sorted([side * 16.1, side * 18.8])
    cmd = [box(p, "Drive cheek", [-5.0, v0, z - 13.2], [5.0, v1, z + 14], "new"),
           cross_hole(p, "Horn centre access", z, 2.9)]
    for direction in (-1, 1):
        za, zb = sorted([z + direction * 6.8, z + direction * 11])
        cmd.append(box(p, f"Horn slot {direction}", [-1, v0-1, za], [1, v1+1, zb], "cut"))
        cmd.append(cross_hole(p, f"Horn slot bottom {direction}", za, 1))
        cmd.append(cross_hole(p, f"Horn slot top {direction}", zb, 1))
    return cmd


def make_foot():
    p = "foot"
    cmds = [box(p, "Continuous foot outline", [-28, -28, 0], [28, 28, 8], "new")]
    for x0, x1 in [(-25, -4), (4, 25)]:
        cmds.append(box(p, "Foot weight relief", [x0, -25, -1], [x1, 25, 9], "cut"))
    for c in [-12, 0, 12]:
        for edge in [-26.5, 26.5]:
            cmds.append(box(p, "Rim lightening window X", [edge-2.0, c-4.5, 2.1],
                            [edge+2.0, c+4.5, 6.0], "cut"))
            cmds.append(box(p, "Rim lightening window Y", [c-4.5, edge-2.0, 2.1],
                            [c+4.5, edge+2.0, 6.0], "cut"))
    cmds.append(box(p, "Base-fixed IMU pad", [-11, -26, 7.8], [11, -10, 10.5]))
    for x in [-8.0, 8.0]:
        cmds.append(box(p, "IMU strap slot", [x-1.15, -22, -1], [x+1.15, -15, 11], "cut"))
    for x in (-19.5, 19.5):
        for y in (-19.5, 19.5):
            lo, hi = sorted((y - 3.6 if y > 0 else y + 3.6, 26 if y > 0 else -26))
            cmds.append(box(p, "Ballast screw landing", [x-3.6, lo, 2.2], [x+3.6, hi, 8]))
            cmds.append(cyl(p, "M2 pilot into foot", [x,y,0], 0.825, 8.5, [0,0,1]))
    cmds.append(box(p, "Recess for steel plate", [-22.7,-22.7,-1], [22.7,22.7,2.3], "cut"))
    cmds.append(box(p, "Bracket pedestal", [-6, 2.6, 7], [6, 5.3, 22.2]))
    return cmds + receiver(p, 1, 44)


def make_middle():
    p = "middle"
    return drive_paddle(p, 1, 44) + [
        box(p, "Middle trim mass lug", [3.8,16.1,49], [14,18.8,56]),
        cross_hole(p, "Middle trim mass tie", 52.5, 1.15, x=10.3),
        box(p, "Outboard lower rail", [-4.5, 16.1, 57.3], [4.5, 18.8, 75.0]),
        box(p, "Orthogonal knee bridge", [-2.0, -1.0, 71.2], [5.0, 18.8, 74.0]),
        *quarter_turn(receiver(p, -1, 94)),
    ]


def make_top():
    p = "top"
    return quarter_turn(drive_paddle(p, -1, 94) + [
        box(p, "Upper ballast spine", [-4.5, -18.8, 107.3], [4.5, -16.1, 143]),
        cross_hole(p, "Ballast tie hole A", 119.0, 1.15),
        cross_hole(p, "Ballast tie hole B", 131.0, 1.15),
    ]) + [
        box(p, "Tip bridge", [0,-4,139.5], [18.8,4,144.5]),
        cyl(p, "Crosswise ground pad", [0, -15.8, 142], 6, 29.8, op="join"),
    ]

def make_ballast():
    p = "ballast"
    cmds = [box(p, "Low steel ballast", [-22.5,-22.5,0.3], [22.5,22.5,2.3], "new")]
    for x in (-19.5, 19.5):
        for y in (-19.5, 19.5):
            cmds.append(cyl(p, "M2 screw clearance", [x,y,-1], 1.1, 4, [0,0,1]))
            cmds.append(primitive("cone","90 degree flush screw seat",p,"cut",
                                  base=[x,y,0.2],radius=2.1,top_radius=1.05,height=1.05))
    return cmds


def servo_proxy(p, side, z):
    # Supplier-envelope reference only. The printed parts fit over the stock ears and horn.
    cmds = [
        local_box(p, "SG90 housing", side, -6.1, 6.1, -12.5, 9.8, z-17.2, z+5.8, "new"),
        local_box(p, "SG90 mounting ears", side, -5.8, 5.8, 5.3, 7.3, z-21.8, z+10.4),
        cross_hole(p, "Lower ear clearance", z-19.45, 1.2),
        cross_hole(p, "Upper ear clearance", z+8.05, 1.2),
        cyl(p, "Output hub", [0, side*9.0, z], 4.75, 3.0, [0, side, 0], "join"),
        cyl(p, "Output spline envelope", [0, side*11.8, z], 2.35, 2.35, [0, side, 0], "join"),
    ]
    return cmds


def horn_proxy(p, side, z):
    cmds = [
        local_box(p, "Stock double-arm horn reference", side, -2.45, 2.45, 14.2, 16.1, z-12.35, z+12.35, "new"),
        cyl(p, "Horn boss", [0, 12.15*side, z], 3.2, 3.95, [0,side,0], "join"),
        cyl(p, "Spline socket", [0, 12.0*side, z], 2.45, 2.25, [0,side,0]),
        cross_hole(p, "Horn screw clearance", z, 0.95),
    ]
    for dz in [-10,-8,8,10]:
        cmds.append(cross_hole(p, f"Horn pilot {dz}", z+dz, 0.55))
    return cmds


def run(cmds, directory, name, args, capture=False):
    script = directory / (name + ".json")
    script.write_text(json.dumps({"commands":cmds}), encoding="utf-8")
    return subprocess.run([CLI, "run", str(script), *args], check=True, text=True,
                          stdout=subprocess.PIPE if capture else subprocess.DEVNULL)


def main():
    part_commands = {"foot":make_foot(), "middle":make_middle(), "top":make_top(), "ballast":make_ballast()}
    accessories = {"sg90_hip":servo_proxy("sg90_hip",1,44),
                   "sg90_knee":quarter_turn(servo_proxy("sg90_knee",-1,94)),
                   "horn_hip":horn_proxy("horn_hip",1,44),
                   "horn_knee":quarter_turn(horn_proxy("horn_knee",-1,94))}
    with tempfile.TemporaryDirectory(prefix="sg90-cad-") as tmp:
        tmp = Path(tmp)
        assembly = [command("document.metadata.set", values={"project":"SG90 Self-righting robot",
                            "description":"Millimetres, Z up; hip Y at z44 and knee X at z94. Base-fixed IMU and recessed steel ballast. Servo and horn reference envelopes."})]
        for p, geometry in {**part_commands,**accessories}.items():
            mat = "steel" if p == "ballast" else "polymer"
            color = {"foot":"#374653","middle":"#CCDDE1","top":"#EF9540","ballast":"#7A818B"}.get(p, "#3273BA" if p.startswith("sg90") else "#F2F0DF")
            finish = [command("material.create",name=p+"_"+mat,density_g_cm3=7.85 if p == "ballast" else 1.24,color=color),
                      command("material.assign",bodies=[p],material=p+"_"+mat)]
            if p in PARTS:
                run(geometry+finish,tmp,p,["--out",str(HERE/(p+".step")),"--out",str(HERE/(p+".stl"))])
            if p == "ballast":
                run(geometry+finish,tmp,p,["--out",str(HERE/(p+".step"))])
            assembly.extend(geometry+finish)
        for p in [*PARTS,"ballast",*ACCESSORIES]:
            assembly.append(command("component.from_bodies",bodies=[p]))
        # A CAD datum is grounded for joint previews; the physics model itself is free in pitch/X/Z.
        assembly.append(command("occurrence.ground",occurrence="foot:1",grounded=True))
        for group in (["foot:1","ballast:1","sg90_hip:1"],["middle:1","horn_hip:1","sg90_knee:1"],["top:1","horn_knee:1"]):
            assembly.append(command("joint.rigid_group",occurrences=group))
        for joint, parent, child, z in (("hip","foot","middle",44),("knee","middle","top",94)):
            assembly.append(command("joint.as_built",type="revolute",name=joint,a=parent+":1",b=child+":1",
                                    at={"occurrence":parent+":1","point":[0,0,z],"z":[0,1,0] if joint=="hip" else [1,0,0]},limits=[[-80,80]]))
        run(assembly,tmp,"assembly",["--save",str(HERE/"assembly.sc"),"--out",str(HERE/"assembly.step")])
    print("Wrote SolidCraft assembly, STEP assembly, and three printable part pairs.")


if __name__ == "__main__":
    main()
