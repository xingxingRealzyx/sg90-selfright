"""Foot, removable graphite sole and the original 45 mm steel plate. Units mm."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sg90_frame", ROOT / "cad/build.py")
frame = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frame)


def loft(name, sections):
    commands, sketches = [], []
    for i, (z, w, d, r, y) in enumerate(sections):
        section = f"{name} section {i + 1}"
        commands.extend([
            frame.command("sketch.create", name=section, plane="XY", offset=z),
            frame.command("sketch.rectangle.rounded", p0=[-w/2, y-d/2], p1=[w/2, y+d/2], radius=r),
            frame.command("sketch.finish"),
        ])
        sketches.append({"sketch": section})
    commands.append(frame.command("solid.loft", name=name+" envelope", operation="new",
                                  body_name=name, sections=sketches))
    return commands


def build_base():
    foot = "base"
    exterior = loft(foot, [
        (2.0,55.1,55.1,12.2,0), (2.65,55.8,55.8,12.7,0), (5.3,55.6,55.6,12.6,0),
        (7.4,54,54,12.1,0), (8.8,50.2,50.2,11.1,0), (10.1,39,40,8.9,-.3),
        (12.4,27.8,32.2,7.0,-1), (15.4,22.2,26.1,5.3,-1.3), (18.0,20.2,24.0,4.5,-1.3),
        (19.4,19.7,23.7,4.25,-1.3), (21.15,19.7,23.6,4.1,-1.3),
    ])
    exterior += loft("Underplate pocket", [
        (1.0,49.,49.,6,0), (4.25,49.,49.,6,0), (6.45,47.5,47.5,7,0),
        (7.15,42.0,42.0,7,0), (7.85,31.0,31.0,6,0)
    ])
    exterior.append(frame.command("solid.combine", name="Hollow underside", target=foot,
                                  tools=["Underplate pocket"], operation="cut", keep_tools=False))
    exterior.extend([
        frame.box(foot,"Assembly clearance for square ballast corners",[-22.9,-22.9,1.5],[22.9,22.9,4.2],"cut"),
        frame.box(foot,"Space above ballast for an IMU",[-10,-7.5,7.4],[10,7.5,10.6],"cut"),
        frame.cyl(foot,"Rear lead exit above the table",[0,-33,6.0],1.9,15,op="cut"),
        frame.box(foot,"Lead channel into the neck",[-2.1,-7.5,7.4],[2.1,-3.3,25.8],"cut"),
    ])
    sole = loft("sole",[(0.,52.7,52.7,11.5,0),(.35,54.5,54.5,12.,0),
                        (1.5,55.3,55.3,12.3,0),(2.,55.1,55.1,12.2,0)])
    for x in (-19.5,19.5):
        for y in (-19.5,19.5):
            exterior.extend([
                frame.cyl(foot,"Steel plate mounting boss",[x,y,4.0],3.05,4.4,[0,0,1],"join"),
                frame.cyl(foot,"M2 pilot",[x,y,3.5],.83,4.55,[0,0,1],"cut")
            ])
            sole.extend([
                frame.cyl("sole","M2 screw passage",[x,y,-1.0],1.12,4,[0,0,1],"cut"),
                frame.primitive("cone","Flush M2 screw head","sole","cut",base=[x,y,-.05],
                                radius=2.13,top_radius=1.08,height=1.05),
            ])
    ballast = frame.make_ballast() + [frame.command("solid.move",bodies=["ballast"],translate=[0,0,1.7])]
    return {foot: exterior, "sole": sole, "ballast": ballast}
