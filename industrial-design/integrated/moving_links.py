"""Integrated porcelain arm, head, removable axis buttons, and keyed TPU tread.

Inputs below use (u,v,h) millimetres in the neutral joint frame. +v follows the
servo output; hip v is world +Y and knee v is world +X. All exported bodies
share the standing assembly's world coordinate system.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile


class Link:
    def __init__(self, name, axis, z):
        self.name, self.axis, self.z = name, axis, z
        self.commands = []

    def xyz(self, u, v, h):
        return [u, v, self.z+h] if self.axis=="Y" else [v, -u, self.z+h]

    def emit(self, command, **params):
        self.commands.append({"command":command,"params":params})

    def act(self, op):
        return {"body_name":self.name} if op=="new" else {"targets":[self.name]}

    def barrel(self, label, u, v, h, radius, length, op="cut"):
        self.emit("solid.cylinder",name=label,base=self.xyz(u,v,h),axis=self.axis,
                  radius=radius,height=length,operation=op,**self.act(op))

    def prism(self, label, lo, hi, op="cut"):
        a,b=self.xyz(*lo), self.xyz(*hi)
        self.emit("solid.box",name=label,corner=[min(j,k) for j,k in zip(a,b)],
                  length=abs(a[0]-b[0]),width=abs(a[1]-b[1]),height=abs(a[2]-b[2]),
                  operation=op,**self.act(op))

    def local_face(self, label, station_v, u0, u1, h0, h1, radius, thickness, op):
        # -(local u) cross world Z points along the positive output axis.
        sk=self.name+" "+label+" profile"
        self.emit("sketch.create",name=sk,plane={"origin":self.xyz(0,station_v,0),
                  "x_dir":[-1,0,0] if self.axis=="Y" else [0,1,0],"y_dir":[0,0,1]})
        self.emit("sketch.rectangle.rounded",p0=[-u1,h0],p1=[-u0,h1],radius=radius)
        self.emit("sketch.finish")
        self.emit("solid.extrude",sketch=sk,name=label,distance=thickness,operation=op,**self.act(op))

    def loft(self, label, profiles, op):
        """Rounded-rectangle stations perpendicular to Z, in local u,v."""
        sections=[]
        for i,(h,w,d,r,cu,cv) in enumerate(profiles):
            sk=f"{self.name} {label} {i+1}"
            cx,cy,cz=self.xyz(cu,cv,h)
            sx,sy=(w,d) if self.axis=="Y" else (d,w)
            self.emit("sketch.create",name=sk,plane="XY",offset=cz)
            self.emit("sketch.rectangle.rounded",p0=[cx-sx/2,cy-sy/2],p1=[cx+sx/2,cy+sy/2],radius=r)
            self.emit("sketch.finish")
            sections.append({"sketch":sk})
        self.emit("solid.loft",name=label,sections=sections,operation=op,**self.act(op))

    def finish(self, color, material="PETG"):
        tag=self.name+" "+material
        self.emit("material.create",name=tag,density_g_cm3=1.21 if material=="TPU95A" else 1.27,color=color)
        self.emit("material.assign",bodies=[self.name],material=tag)


def cheek(p):
    # Positive-v surface of the horn is 13.60. The 0.04mm neutral mounting
    # gap is closed by its two conventional horn screws, at ±8 mm on the arm.
    p.local_face("Porcelain rounded drive cheek",13.64,-7.30,7.30,-11.80,15.20,6.85,2.96,"new")
    for h in (-8.,8.):
        p.barrel("Horn screw through hole",0,13.3,h,.92,4.)
        p.barrel("Low-profile screw seat",0,15.85,h,1.72,1.15)
    p.barrel("Spline screwdriver access",0,13.35,0,3.84,4.2)
    p.barrel("Axis-button internal detent groove",0,14.58,0,4.13,1.02)
    p.barrel("Nail access under button",4.9,16.14,0,1.02,.72)


def axis_button(name, axis, z):
    p=Link(name,axis,z)
    # The flush blue face hides the service hole. Pinch reliefs divide only the
    # pilot; the solid 1.8-mm face remains removable with a fingernail/pick.
    p.barrel("Satin blue service button",0,16.67,0,5.20,1.80,"new")
    p.barrel("Spring pilot",0,14.86,0,3.68,1.87,"join")
    p.barrel("Snap retaining ridge",0,14.87,0,3.99,.54,"join")
    p.barrel("Pilot cavity",0,14.62,0,2.05,2.09)
    p.prism("First split in the pilot",[-.53,14.50,-4.35],[.53,16.32,-1.60])
    p.prism("Second split in the pilot",[-.53,14.50,1.60],[.53,16.32,4.35])
    p.finish("#285CC0")
    return p


def middle():
    p=Link("middle_link","Y",44.)
    cheek(p)
    p.loft("Flow from cheek into central neck",[
        (10.8,11.0,2.35,.85,0,15.12),(14.8,13.4,2.92,1.02,0,15.05),
        (18.5,15.05,5.4,1.9,-.25,13.57),(21.6,16.35,9.3,3.1,-.75,9.86),
        (23.50,16.95,13.0,3.8,-.90,6.20),(25.17,16.75,15.4,4.05,-.95,3.00)
    ],"join")
    # Housing's sole mating pad z=69.4..71.6. The shoulder ends at z=69.17;
    # only this tenon enters the pad, sharing 1.65 mm of positive B-rep volume.
    p.prism("Integral joint-housing weld tenon",[-4.47,-4.50,24.65],[2.46,4.50,27.05],"join")
    p.loft("Rear cable saddle from knee to hip",[
        (18.4,5.8,4.8,1.25,-7.7,13.1),(20.3,5.9,4.8,1.25,-8.0,11.7),
        (22.2,5.9,4.8,1.25,-8.3,9.1),(23.8,6.,4.8,1.25,-8.5,5.7),
        (25.4,6.,4.8,1.25,-8.7,2.2)
    ],"cut")
    p.finish("#F1EDE3")
    return p


def top():
    p=Link("top_link","X",94.)
    cheek(p)
    p.loft("Tapered upper spine and curved tip shoulder",[
        (10.8,11.0,2.35,.85,0,15.12),(14.8,13.3,2.92,1.02,0,15.05),
        (18.7,15.2,5.7,2.,0,13.6),(24.5,16.4,12.0,3.8,0,8.35),
        (30.7,15.15,14.25,4.6,0,3.05),(36.4,13.6,13.1,4.3,0,-.30),
        (40.,12.4,11.9,4.1,0,-1.68),(41.75,11.9,10.75,3.8,0,-2.6)
    ],"join")
    # A rounded internal relief with its entry on the rear face lightens the
    # thickest upper stretch; the running front and both long edges stay intact.
    p.local_face("Open back lightening pocket",-8.70,-3.0,3.0,30.1,40.4,2.65,7.0,"cut")
    # The TPU slides along Y. White key and tongue remain hidden in side view.
    p.prism("Tip tread supporting tongue",[-9.20,-4.13,41.44],[9.20,-1.07,48.0],"join")
    p.emit("solid.cylinder", name="Hidden transverse tread key",base=[-2.60,-12.2,142.0],
           axis="Y",radius=2.80,height=24.4,operation="join",targets=[p.name])
    p.finish("#F1EDE3")
    return p


def tread():
    # Same world datum as top, but with local v along +Y to describe the socket.
    p=Link("tip_tread","Y",142.)
    p.barrel("Graphite TPU ground tread",-2.60,-16.30,0,6.0,32.6,"new")
    p.barrel("Deep sliding bearing socket",-2.60,-12.80,0,2.88,25.85)
    p.barrel("Flexible retaining mouth",-2.60,-16.55,0,2.63,3.85)
    p.prism("Open neck slot for the structural tongue",[-4.26,-16.55,-6.42],[-.94,13.05,.30])
    p.finish("#343738","TPU95A")
    return p


def build_links():
    parts=(middle(),top(),axis_button("hip_blue_cap","Y",44.),
           axis_button("knee_blue_cap","X",94.),tread())
    return {part.name:part.commands for part in parts}


if __name__=="__main__":
    executable=os.environ.get("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"
    with tempfile.TemporaryDirectory(prefix="sg90-integrated-links-") as tmp:
        for name,commands in build_links().items():
            raw=Path(tmp)/(name+".json");raw.write_text(json.dumps({"commands":commands}))
            run=subprocess.run([executable,"eval",str(raw)],capture_output=True,text=True,check=True)
            print(name,run.stdout[:190])
