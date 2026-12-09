"""Build the white FDM fit samples on the existing eight-body SG90 assembly (mm)."""
import json
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

OUT = Path(__file__).resolve().parent
CLI = os.environ.get("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"
WHITE, BLUE = "#F3F0E7", "#275FC0"


class Part:
    def __init__(self, name):
        self.name = name
        self.commands = []

    def add(self, kind, **params):
        self.commands.append({"command": kind, "params": params})

    def box(self, label, lo, hi, operation="cut"):
        target = {"body_name": self.name} if operation == "new" else {"targets":[self.name]}
        dx, dy, dz = [round(b-a,5) for a,b in zip(lo,hi)]
        self.add("solid.box", name=label, corner=lo, length=dx, width=dy, height=dz, operation=operation, **target)

    def cylinder(self, label, base, axis, radius, length, operation="cut"):
        target = {"body_name": self.name} if operation == "new" else {"targets":[self.name]}
        self.add("solid.cylinder", name=label, base=base, axis=axis, radius=radius, height=length,
                 operation=operation, **target)

    def loft(self, label, name, profiles):
        sections = []
        for i,(z,w,d,r,x,y) in enumerate(profiles):
            sk=f"{self.name} {label} {i+1}"
            self.add("sketch.create",name=sk,plane="XY",offset=z)
            self.add("sketch.rectangle.rounded",p0=[x-w/2,y-d/2],p1=[x+w/2,y+d/2],radius=r)
            self.add("sketch.finish")
            sections.append({"sketch":sk})
        self.add("solid.loft",name=self.name+" "+label,body_name=name,sections=sections,operation="new")

    def finish(self, color):
        self.add("material.create",name=self.name+"_PETG",density_g_cm3=1.27,color=color)
        self.add("material.assign",bodies=[self.name],material=self.name+"_PETG")
        self.add("appearance.assign", bodies=[self.name], color=color, pbr=None)
        return self


def base_shell():
    p=Part("base_shell")
    # Front-of-base apron: the negative-Y IMU bay stays entirely open.
    stations=[(.75,63.5,63.5,5.5,0,0),(8.3,63.5,63.5,5.5,0,0),
              (11.5,62.0,61.7,5.8,0,0),(19.,41.5,42.5,5.2,0,.4),
              (25.5,28.5,28.3,4.3,0,.6)]
    p.loft("outer rim-to-neck",p.name,stations)
    # Increase radial thickness on steep slopes to keep ~2mm normal walls.
    inner=[]
    for (z,w,d,r,x,y), radial in zip(stations,(2.55,2.55,3.1,3.5,3.3)):
        inner.append((z,w-2*radial,d-2*radial,max(1.25,r-radial),x,y))
    inner[0]=(inner[0][0]-.6,*inner[0][1:]);inner[-1]=(inner[-1][0]+.65,*inner[-1][1:])
    p.loft("interior offset","base aperture tool",inner)
    p.add("solid.combine",target=p.name,tools=["base aperture tool"],operation="cut",keep_tools=False)
    # A continuous low back rim closes the silhouette without covering the IMU.
    p.box("Rear installation and IMU opening",[-45,-45,7.15],[45,.65,31])
    p.box("Rear harness exit",[-7.5,-40.,5.3],[7.5,-23.5,29.0])
    p.box("Paired lower tie windows",[-40,10.1,2.95],[40,13.9,5.65])
    p.box("Paired upper strap returns",[-40,10.1,8.55],[40,13.9,11.05])
    return p.finish(WHITE)


def middle_shell():
    p=Part("middle_shell")
    # Constant outboard land Y=22 faces the bed. Other walls return toward -Y.
    p.loft("outer fairing",p.name,[(47.8,23.6,8.4,2.0,4.5,17.8),
            (54.8,23.6,8.4,2.,4.5,17.8),(62.8,15.4,8.4,2.,.4,17.8),
            (74.6,14.8,8.4,2.,.1,17.8)])
    p.box("Open U for the outboard rail",[-5.0,5.,46],[5.,19.25,77])
    p.box("Lower mass-lug clearance",[3.,5.,47.4],[14.5,19.25,56.65])
    p.box("Lower servo cover service sweep",[-23.,5.,46.],[6.6,24.,57.0])
    p.cylinder("M2 stand-off",[10.3,18.88,52.5],"Y",2.6,.53,"join")
    p.cylinder("M2 pass-through into existing lug",[10.3,14,52.5],"Y",1.225,12)
    return p.finish(WHITE)


def upper_shell():
    p=Part("upper_shell")
    # The upper printed spine sits at X=16.1..18.8 and projects from the knee.
    p.loft("slender outer roof",p.name,[(109.5,8.0,15.2,2.,17.65,0),
            (115.,8.0,15.0,2.,17.65,0),(130.5,8.0,14.6,1.95,17.65,0),
            (138.5,8.0,14.3,1.95,17.65,0)])
    p.box("Open U around the upper rail",[8.,-5.,107.],[19.25,5.,141.])
    for z in (119.,131.):
        p.cylinder(f"Screw land z{z}",[18.88,0,z],"X",2.65,.54,"join")
        p.cylinder(f"M2 original ballast-hole access z{z}",[14.2,0,z],"X",1.225,11.)
    return p.finish(WHITE)


def bezel(name, axis, z):
    p=Part(name)
    def point(side,out,rel):
        return [side,out,z+rel] if axis=="Y" else [out,-side,z+rel]
    def slab(label,a,b,c,d,e,f,op):
        lo,hi=point(a,c,e),point(b,d,f)
        p.box(label,[min(i,j) for i,j in zip(lo,hi)],[max(i,j) for i,j in zip(lo,hi)],op)
    # Screw the removable blue plate through the existing ±8 mm horn slots.
    # The large centre opening leaves the spline screw visible and serviceable.
    slab("Recessed bridge",-3.6,3.6,18.98,21.18,-8.,8.,"new")
    p.cylinder("Raised pivot annulus",point(0,18.98,0),axis,6.25,2.65,"join")
    for rel in (-8.,8.):
        p.cylinder("Rounded screw ear",point(0,18.98,rel),axis,3.6,2.2,"join")
        p.cylinder("Horn screw clearance",point(0,18.5,rel),axis,.90,3.5,"cut")
    p.cylinder("Spline screw access",point(0,18.5,0),axis,3.3,4.1,"cut")
    return p.finish(BLUE)


def cli_build(commands, target, args):
    target.write_text(json.dumps({"commands":commands}))
    call=[CLI,"run",str(target)]
    subprocess.run(call+args,check=True,stdout=subprocess.DEVNULL)


def printable_stl(source, dest, rotation):
    # Preserve facet order/winding; transform normals and vertices to a stable
    # bed orientation. The assembled SC and STEP retain their design datums.
    source_bytes=source.read_bytes()
    count=int.from_bytes(source_bytes[80:84],"little")
    if len(source_bytes)!=84+count*50:
        raise ValueError("Expected binary STL")
    dtype=np.dtype([("normal","<f4",(3,)),("v","<f4",(3,3)),("attr","<u2")])
    mesh=np.frombuffer(source_bytes,offset=84,dtype=dtype).copy()
    R=np.asarray(rotation,dtype=float)
    if not np.isclose(np.linalg.det(R),1):
        raise ValueError("Print transform must be a proper rotation")
    mesh["normal"]=mesh["normal"]@R.T
    positions=mesh["v"]@R.T; lo=positions.min(axis=(0,1)); hi=positions.max(axis=(0,1))
    mesh["v"]=positions-lo
    dest.write_bytes(source_bytes[:84]+mesh.tobytes())
    return {"assembly_to_print_R":R.tolist(),"translation_mm":(-lo).tolist(),
            "size_mm":(hi-lo).tolist(),"triangles":count}


def module_from(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def original_with_tips():
    """Original eight component recipes; only the top contact pad is split for TPU."""
    tip=module_from(OUT/"tip"/"build.py","sg90_print_tips")
    frame=tip.frame
    components={"foot":frame.make_foot(),"middle":frame.make_middle(),"top":tip.upper_link(),
                "ballast":frame.make_ballast(),"sg90_hip":frame.servo_proxy("sg90_hip",1,44),
                "sg90_knee":frame.quarter_turn(frame.servo_proxy("sg90_knee",-1,94)),
                "horn_hip":frame.horn_proxy("horn_hip",1,44),
                "horn_knee":frame.quarter_turn(frame.horn_proxy("horn_knee",-1,94))}
    for name, y0, sign in (("left_tip_pad",-15.8,1),("right_tip_pad",14.,-1)):
        commands=tip.sleeve()
        for command in commands:
            params=command["params"]
            if "body_name" in params: params["body_name"]=name
            if "targets" in params: params["targets"]=[name]
            x,y,z=params["base"]
            params["base"]=[x,y0+sign*z,142.-sign*y]
            ax,ay,az=params["axis"]
            params["axis"]=[ax,sign*az,-sign*ay]
        components[name]=commands
    out=[]
    for name, cmds in components.items():
        is_pad=name.endswith("tip_pad")
        color={"foot":"#E4E1D7","middle":"#DADAD1","top":"#EAE7DE","ballast":"#737A7D"}.get(
            name, "#32393C" if is_pad else "#3274B8" if name.startswith("sg90") else "#F1F0E5")
        density=7.85 if name=="ballast" else 1.21 if is_pad else 1.27
        material=name+("_steel" if name=="ballast" else "_TPU" if is_pad else "_reference")
        out.extend(cmds)
        out.extend([frame.command("material.create",name=material,density_g_cm3=density,color=color),
                    frame.command("material.assign",bodies=[name],material=material)])
    out.extend(frame.command("component.from_bodies",bodies=[n]) for n in components)
    out.append(frame.command("occurrence.ground",occurrence="foot:1",grounded=True))
    for group in (["foot","ballast","sg90_hip"],["middle","horn_hip","sg90_knee"],
                  ["top","horn_knee","left_tip_pad","right_tip_pad"]):
        out.append(frame.command("joint.rigid_group",occurrences=[n+":1" for n in group]))
    for joint,parent,child,z,axis in (("hip","foot","middle",44,[0,1,0]),("knee","middle","top",94,[1,0,0])):
        out.append(frame.command("joint.as_built",type="revolute",name=joint,a=parent+":1",b=child+":1",
                                 at={"occurrence":parent+":1","point":[0,0,z],"z":axis},limits=[[-80,80]]))
    return out


def main():
    parts=[base_shell(),middle_shell(),upper_shell(),bezel("hip_bezel","Y",44.),
           bezel("knee_bezel","X",94.)]
    servo_cover=module_from(OUT/"servo"/"cover.py","sg90_print_servo_cover").servo_cover
    parts += [servo_cover("hip_servo_shell","Y",44.),servo_cover("knee_servo_shell","X",94.)]
    rotations=[np.eye(3),[[1,0,0],[0,0,1],[0,-1,0]],[[0,0,1],[0,1,0],[-1,0,0]],
               [[1,0,0],[0,0,-1],[0,1,0]]]
    commands=[{"command":"document.metadata.set","params":{"values":{"project":"FDM white fit shells",
      "description":"Companion PETG shrouds and cobalt removable bezels. Baseline eight components retained, original Y/X revolute pivots."}}}]
    commands.extend(original_with_tips())
    names=["base_shell","middle_shell","upper_shell","axis_bezel"]
    mapping={}
    with tempfile.TemporaryDirectory(prefix="sg90-print-build-") as folder:
        work=Path(folder);script=work/"part.json"
        for i,p in enumerate(parts):
            commands.extend(p.commands)
            if p.name.endswith("servo_shell"):
                commands.append({"command":"appearance.assign","params":{"bodies":[p.name],"color":WHITE,"pbr":None}})
            if i<len(names):
                raw=work/"assembly-frame.stl"
                cli_build(p.commands,script,["--out",str(raw)])
                mapping[names[i]]=printable_stl(raw,work/(names[i]+".stl"),rotations[i])
                shutil.copy2(work/(names[i]+".stl"),OUT/(names[i]+".stl"))
            commands.append({"command":"component.from_bodies","params":{"bodies":[p.name]}})
        for host,covers in (("foot",["base_shell","hip_servo_shell"]),("middle",["middle_shell","hip_bezel","knee_servo_shell"]),("top",["upper_shell","knee_bezel"])):
            commands.append({"command":"joint.rigid_group","params":{"occurrences":[host+":1",*(s+":1" for s in covers)]}})
        camera={"target":[0,0,72],"yaw":-2.27,"pitch":.22,"distance":230,"fov":0}
        commands += [{"command":"view.save","params":{"name":"Shell fit inspection","camera":camera}},
                     {"command":"render.settings.set","params":{"name":"Print sample studio","set":{"camera":camera,
                      "width":840,"height":920,"background":[220,224,224],"exposure_ev":.22,"environment_intensity":1.1}}}]
        sc,step,png=[work/("print-fit."+ext) for ext in ("sc","step","png")]
        cli_build(commands,script,["--save",str(sc),"--out",str(step)])
        for artifact in (sc,step): shutil.copy2(artifact,OUT/artifact.name)
        subprocess.run([CLI,"render",str(sc),"--setup","Print sample studio","--out",str(png),
                        "--width","840","--height","920","--overwrite"],check=True,stdout=subprocess.DEVNULL)
        shutil.copy2(png,OUT/png.name)
    (OUT/"print-frame.json").write_text(json.dumps(mapping,indent=2)+"\n")


if __name__=="__main__":
    main()
