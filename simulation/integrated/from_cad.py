"""Create matching MuJoCo and Bullet robots from the final SolidCraft assembly, in metres."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
import trimesh


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAD = ROOT / "industrial-design/integrated"
ASSETS = HERE / "assets"
LINKS = {
    "base": (4, ["base","sole","ballast","hip_lid","hip_servo"]),
    "middle": (44, ["middle_link","knee_lid","knee_servo","hip_horn","hip_blue_cap"]),
    "top": (94, ["top_link","knee_horn","knee_blue_cap","tip_tread"]),
}
BANDS = {
    "base": [(-.1,8.7), (8.7,21.8), (21.8,57.9)],
    "middle": [(32.0,57.8), (57.8,71), (71,108)],
    "top": [(82,108), (108,120.2), (120.2,136.0)],
}
COLORS = {"porcelain":".91 .86 .75 1","dark":".115 .12 .125 1","cobalt":".03 .19 .60 1",
          "steel":".45 .48 .50 1","servo":".09 .29 .66 1","horn":".91 .88 .76 1"}
sub = ET.SubElement


def vals(x):
    return " ".join(f"{v:.10g}" for v in x)


def style(name):
    if name in ("tip_tread","sole"): return "dark"
    if name.endswith("cap"): return "cobalt"
    if name.endswith("servo"): return "servo"
    if name.endswith("horn"): return "horn"
    if name=="ballast": return "steel"
    return "porcelain"


def write_xml(tree,path):
    ET.indent(tree,space="  ")
    path.write_bytes(ET.tostring(tree,encoding="utf-8",xml_declaration=True))


def get_parts():
    names=sum((parts for _,parts in LINKS.values()),[])
    cli=os.getenv("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"
    with tempfile.TemporaryDirectory() as t:
        directory=Path(t)
        cmds=[{"command":"file.export","params":{"bodies":[n],"format":"stl","path":str(directory/(n+".stl"))}}
              for n in names if not (CAD/"stl-native"/(n+".stl")).is_file()]
        script=directory/"export.json";script.write_text(json.dumps({"commands":cmds}))
        subprocess.run([cli,"run",str(script),"--in",str(CAD/"robot.sc")],stdout=subprocess.DEVNULL,check=True)
        return {n:trimesh.load_mesh((directory/(n+".stl")) if (directory/(n+".stl")).exists()
                                    else CAD/"stl-native"/(n+".stl")) for n in names}


def band_hull(meshes,lo,hi):
    all_points=[]
    for mesh in meshes:
        v=mesh.vertices
        within=(v[:,2]>=lo)&(v[:,2]<=hi)
        if within.any(): all_points.append(v[within])
        for z in (lo,hi):
            if v[:,2].min() < z < v[:,2].max():
                line=trimesh.intersections.mesh_plane(mesh,[0,0,1],[0,0,z])
                if len(line): all_points.append(line.reshape(-1,3))
    cloud=np.unique(np.vstack(all_points).round(5),axis=0)
    # Support samples on each band extremity give a small convex collision mesh.
    hull=ConvexHull(cloud)
    points=cloud[hull.vertices]
    angles=np.linspace(0,2*np.pi,12,endpoint=False)
    dirs=np.array([[np.cos(a),np.sin(a),s] for a in angles for s in (-2,-.35,.35,2)]
                  + [[0,0,-1],[0,0,1]])
    subset=points[np.unique((points@dirs.T).argmax(axis=0))]
    return trimesh.convex.convex_hull(subset,repair=True)


def add_inertia(u, mass, center, I):
    inert=sub(u,"inertial");sub(inert,"origin",xyz=vals(center),rpy="0 0 0")
    sub(inert,"mass",value=str(mass));sub(inert,"inertia",**{k:f"{x:.12g}" for k,x in zip(
        ("ixx","iyy","izz","ixy","ixz","iyz"),(I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]))})


def write_models():
    ASSETS.mkdir(exist_ok=True); meshes=get_parts()
    tree=ET.parse(ROOT/"robot.xml").getroot();world=tree.find("worldbody");world.remove(world.find("body"))
    asset=tree.find("asset");asset.clear()
    for name,rgba in COLORS.items(): sub(asset,"material",name=name,rgba=rgba)
    sub(tree,"statistic",center="0 0 0.078",extent="0.19")
    base_floor=world.find('geom');base_floor.set("contype","1");base_floor.set("conaffinity","2")
    base_floor.set("friction",".8 .003 .00002")
    tree.find("default").find("geom").set("friction",".8 .003 .00002")
    urdf=ET.Element("robot",name="porcelain_sg90")
    report={"native_solidcraft_sha256":hashlib.sha256((CAD/"robot.sc").read_bytes()).hexdigest(),"length_unit":"m",
            "inertia_unit":"kg m^2","mass_unit":"kg","links":{},
            "assumptions":"Closed CAD mesh mass properties. Steel 7850, PETG 1270, TPU 1210 kg/m3. Case envelope normalized to 9 g per SG90, each stock horn to 0.45 g. Printed parts use solid material density. Electronics and screws are lumped at nominal positions; no onboard battery."}
    for name,rgba in COLORS.items(): sub(sub(urdf,"material",name=name),"color",rgba=rgba)
    parent=world
    for key,(height,names) in LINKS.items():
        origin=np.array([0.,0.,height]); parent=sub(parent,"body",name=key,pos=vals([0,0,{"base":.004,"middle":.040,"top":.050}[key]]))
        u=sub(urdf,"link",name=key)
        if key=="base": sub(parent,"freejoint",name="root")
        else:
            axis="0 1 0" if key=="middle" else "1 0 0";joint="hip" if key=="middle" else "knee"
            sub(parent,"joint",name=joint,type="hinge",axis=axis,**{"class":"servo_joint"})
            jointnode=sub(urdf,"joint",name=joint,type="revolute")
            sub(jointnode,"parent",link="base" if key=="middle" else "middle");sub(jointnode,"child",link=key)
            sub(jointnode,"origin",xyz="0 0 "+(".040" if key=="middle" else ".050"),rpy="0 0 0")
            sub(jointnode,"axis",xyz=axis);sub(jointnode,"limit",lower="-1.3962634",upper="1.3962634",effort=".1765",velocity="8.73")
        masses=[];centers=[];inertias=[];details={}
        for name in names:
            local=meshes[name].copy();local.apply_translation(-origin);local.apply_scale(.001)
            local.export(ASSETS/(name+".stl"))
            mass={"steel":7850,"porcelain":1270,"cobalt":1270,"dark":1210,"servo":1,"horn":1}[style(name)]*local.volume
            if name.endswith("_servo"): mass=.009
            if name.endswith("_horn"): mass=.00045
            masses.append(mass);centers.append(local.center_mass);inertias.append(local.moment_inertia*mass/local.volume)
            details[name]=mass
            sub(asset,"mesh",name="skin_"+name,file="assets/"+name+".stl")
            sub(parent,"geom",name="visual_"+name,type="mesh",mesh="skin_"+name,material=style(name),group="1",contype="0",conaffinity="0",mass="0")
            visual=sub(u,"visual",name=name);sub(sub(visual,"geometry"),"mesh",filename="assets/"+name+".stl");sub(visual,"material",name=style(name))
        extra={"base":(.0021,[0,-.002,.003]),"middle":(.0010,[0,-.002,.023]),"top":(.0004,[.014,0,.002])}[key]
        masses.append(extra[0]);centers.append(np.array(extra[1]));inertias.append(np.eye(3)*extra[0]*.004**2/6);details["estimated_ancillaries"]=extra[0]
        mass=sum(masses);center=np.average(centers,axis=0,weights=masses);tensor=np.zeros((3,3))
        for m,c,i in zip(masses,centers,inertias):
            d=c-center;tensor+=i+m*((d@d)*np.eye(3)-np.outer(d,d))
        packed=[*np.diag(tensor),tensor[0,1],tensor[0,2],tensor[1,2]]
        sub(parent,"inertial",mass=f"{mass:.10g}",pos=vals(center),fullinertia=vals(packed));add_inertia(u,mass,center,tensor)
        report["links"][key]={"mass":mass,"com":center.tolist(),"full_inertia":packed,"part_masses":details}
        def collider(name,kind,**attrib):
            return sub(parent,"geom",name=name,type=kind,contype="2",conaffinity="1",group="3",rgba="0 0 0 0",mass="0",**attrib)
        for j,(lo,hi) in enumerate(BANDS[key]):
            part=key+"_hull_"+str(j); m=band_hull([meshes[n] for n in names],lo,hi);m.apply_translation(-origin);m.apply_scale(.001)
            m.export(ASSETS/(part+".stl"));sub(asset,"mesh",name=part,file="assets/"+part+".stl")
            collider(part,"mesh",mesh=part)
            col=sub(u,"collision",name=part);sub(sub(col,"geometry"),"mesh",filename="assets/"+part+".stl")
        if key=="base":
            # An inset sole patch gives the planar centre a contact primitive; the hull supplies the rounded rim.
            collider("foot_plate","box",pos="0 0 -.0035",size=".016 .025 .0005")
            col=sub(u,"collision",name="foot_plate");sub(col,"origin",xyz="0 0 -.0035",rpy="0 0 0");sub(sub(col,"geometry"),"box",size=".032 .050 .001")
        if key=="top":
            collider("tip_pad","cylinder",pos="-.0026 0 .048",quat=".70710678 .70710678 0 0",size=".006 .0163")
            col=sub(u,"collision",name="tip_pad");sub(col,"origin",xyz="-.0026 0 .048",rpy="1.57079632679 0 0")
            sub(sub(col,"geometry"),"cylinder",radius=".006",length=".0326")
            sub(parent,"site",name="head_tip",pos="-.0026 0 .054",size=".0003",rgba="0 0 0 0")
            sub(parent,"site",name="push_point",pos="-.0026 0 .048",size=".0003",rgba="0 0 0 0")
    world.find('light').set("castshadow","true")
    write_xml(tree,HERE/"showcase.xml");write_xml(urdf,HERE/"robot.urdf")
    lean=copy.deepcopy(tree)
    for b in lean.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("name","").startswith("visual_"): b.remove(g)
    a=lean.find("asset")
    for mesh in list(a.findall("mesh")):
        if mesh.get("name","").startswith("skin_"): a.remove(mesh)
    write_xml(lean,HERE/"train.xml");(HERE/"mass-properties.json").write_text(json.dumps(report,indent=2)+"\n")
    print([(k,round(v["mass"]*1000,2)) for k,v in report["links"].items()])


if __name__=="__main__":
    write_models()
