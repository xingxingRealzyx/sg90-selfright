"""Rebuild the smoked-teal shells on the original orthogonal SolidCraft assembly (mm)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[1] / "cad" / "assembly.sc"
CLI = os.environ.get("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"


def main():
    commands = []

    def add(command, **params):
        commands.append({"command": command, "params": params})

    def loft(name, stations):
        profiles = []
        for i, (z, w, d, r, x, y) in enumerate(stations):
            sketch = f"{name} section {i+1}"
            add("sketch.create", name=sketch, plane="XY", offset=z)
            add("sketch.rectangle.rounded", p0=[x-w/2, y-d/2], p1=[x+w/2, y+d/2], radius=r)
            add("sketch.finish")
            profiles.append({"sketch": sketch})
        add("solid.loft", name=name+" outer", body_name=name, sections=profiles, operation="new")

    def shell(name, profiles):
        loft(name, profiles)
        # Sandwich the rim faces between the extended inner stations. The three
        # windows are real hollow parts with nominal 1.2 mm wall clearance.
        inner = [(z, w-2.4, d-2.4, max(r-1.2, .6), x, y) for z,w,d,r,x,y in profiles]
        inner[0] = (inner[0][0]-.7, *inner[0][1:])
        inner[-1] = (inner[-1][0]+.7, *inner[-1][1:])
        core = name + " cavity tool"
        loft(core, inner)
        add("solid.combine", target=name, tools=[core], operation="cut", keep_tools=False)

    def cyl(body, label, base, axis, r, h, op):
        ref = {"body_name":body} if op == "new" else {"targets":[body]}
        add("solid.cylinder", name=label, base=base, axis=axis, radius=r, height=h, operation=op, **ref)

    def boxcut(body, name, corner, dims):
        add("solid.box", name=name, corner=corner, length=dims[0], width=dims[1], height=dims[2],
            targets=[body], operation="cut")

    def paint(body, color, alpha=1., rough=.48, metal=0.):
        params = {"bodies":[body], "color":color}
        if alpha < 1.:
            params["opacity"] = alpha
        else:
            params["pbr"] = {"roughness":rough, "metallic":metal, "dielectric_ior":1.48}
        add("appearance.assign", **params)

    add("document.metadata.set", values={"project":"Smoke / optical teal",
        "description":"Industrial design concept built on the two-SG90 free-root assembly. Hollow smoked windows and exposed servo pivots; dimensions in millimetres."})
    for comp,col in (("foot","#44555C"),("middle","#65767A"),("top","#607277")):
        add("appearance.assign",components=[comp],color=col)
    rim = "Graphite ground bumper"
    loft(rim, [(0,59.4,59.4,5.6,0,0),(.8,60.6,60.6,6.2,0,0),
               (5.7,60.6,60.6,6.2,0,0),(6.9,59.5,59.5,5.8,0,0)])
    boxcut(rim,"Clear original square foot",[-28.2,-28.2,-1],[56.4,56.4,10])
    paint(rim,"#293A41",rough=.70)
    skirt = "Teal base skirt"
    shell(skirt,[(7.5,56.8,56.8,6.2,0,0),(11.2,46,47,6.5,0,.5),
                 (19.5,27,33,5.0,0,1.3),(35.0,25,30,4.7,0,1.3),
                 (44.8,25.5,31.5,4.8,0,1.3)])
    cyl(skirt,"Hip service opening",[0,-28,44],"Y",8.6,56,"cut")
    # The lower edge of each viewing port flows out of the tapered deck.
    boxcut(skirt,"Servo lens opening",[-7.1,-30,29],[14.2,60,25])
    paint(skirt,"#398088",.34)
    central = "Teal knee canopy"
    shell(central,[(51.7,20,12,3.2,3.1,14.6),(60,17,12.8,3.1,1.8,14.0),
                   (70.4,20,18,3.6,1.3,10.7),(81.8,34.8,25.5,4.8,1.7,1.0),
                   (95.0,36.4,25.4,5.4,1.4,.4)])
    cyl(central,"Knee bearing opening",[-30,0,94],"X",8.8,60,"cut")
    boxcut(central,"Knee service cutout",[-28,-7.0,83.5],[56,14,24])
    paint(central,"#397F85",.35)
    crown = "Teal head fairing"
    shell(crown,[(98.8,14.5,19.6,3.1,15.3,0),(108.5,12.0,17.8,3.1,16.0,0),
                 (129.5,10.0,13.5,3.0,16.4,0),(140.5,14.0,13.0,3.4,13.2,0)])
    paint(crown,"#3D8B90",.36)
    cap = "Amber contact sleeve"
    cyl(cap,"Elastomer impact sleeve",[0,-17.0,142],"Y",6.8,32.3,"new")
    cyl(cap,"Press-fit bore",[0,-15.85,142],"Y",5.98,29.95,"cut")
    paint(cap,"#EE8D28",rough=.60)
    def bearing(name, base, axis):
        cyl(name,"Brushed retaining ring",base,axis,3.75,1.1,"new")
        bore=list(base); i=1 if axis=="Y" else 0; bore[i]-=.15
        cyl(name,"Shaft screw access",bore,axis,1.5,1.4,"cut")
        paint(name,"#A4ABA9",rough=.27,metal=.7)
    hip_ring, knee_ring = "Hip service ring", "Knee service ring"
    bearing(hip_ring,[0,18.81,44],"Y")
    bearing(knee_ring,[18.81,0,94],"X")
    groups = {"foot":[rim,skirt], "middle":[central,hip_ring], "top":[crown,cap,knee_ring]}
    for host, names in groups.items():
        for name in names:
            add("component.from_bodies",bodies=[name])
        add("joint.rigid_group",occurrences=[host+":1",*(name+":1" for name in names)])
    camera={"target":[0,0,73],"yaw":-.80,"pitch":.19,"distance":225,"fov":0}
    add("view.save",name="Inspection front quarter",camera=camera)
    add("render.settings.set",name="Smoke studio",set={"camera":camera,"width":920,"height":1000,
        "background":[220,225,225],"environment_intensity":1.05,"exposure_ev":.22})
    with tempfile.TemporaryDirectory(prefix="sg90-smoke-") as tmp:
        tmp=Path(tmp)
        script=tmp/"features.json";script.write_text(json.dumps({"commands":commands}))
        subprocess.run([CLI,"run",str(script),"--in",str(SOURCE),"--save",str(tmp/"smoke.sc"),
                        "--out",str(tmp/"smoke.step")],stdout=subprocess.DEVNULL,check=True)
        subprocess.run([CLI,"render",str(tmp/"smoke.sc"),"--setup","Smoke studio","--out",str(tmp/"smoke.png"),
                        "--width","920","--height","1000","--overwrite"],check=True,stdout=subprocess.DEVNULL)
        for extension in ("sc","step","png"):
            shutil.copy2(tmp/("smoke."+extension), OUT/("smoke."+extension))


if __name__ == "__main__":
    main()
