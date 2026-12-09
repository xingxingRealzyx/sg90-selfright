"""Rebuild the porcelain colourway study using the native SolidCraft CLI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


OUT = Path(__file__).resolve().parent
CLI = os.environ.get("SOLIDCRAFT_CLI") or shutil.which("solidcraft-cli") or "/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli"
commands = []


def feature(kind, **params):
    commands.append({"command": kind, "params": params})


def sections(body, profiles):
    """A loft through rounded rectangles with matching perimeter sections."""
    stations = []
    for i, (z, width, depth, radius, cx, cy) in enumerate(profiles):
        sk = f"{body} profile {i + 1}"
        feature("sketch.create", name=sk, plane="XY", offset=z)
        feature("sketch.rectangle.rounded", p0=[cx-width/2, cy-depth/2],
                p1=[cx+width/2, cy+depth/2], radius=radius)
        feature("sketch.finish")
        stations.append({"sketch":sk})
    feature("solid.loft", name=body+" envelope", sections=stations, operation="new", body_name=body)


def cylinder(body, name, radius, length, base, axis, op="new"):
    target = {"body_name":body} if op == "new" else {"targets":[body]}
    feature("solid.cylinder",name=name,radius=radius,height=length,base=base,axis=axis,operation=op,**target)


def finish(body, color, roughness=0.43, metal=0):
    feature("appearance.assign",bodies=[body],color=color,pbr={"roughness":roughness,
            "metallic":metal,"dielectric_ior":1.48})


def section(z,w,d,r,dx=0,dy=0):
    return z,w,d,r,dx,dy


def mouth(body,axis,z,r):
    base = [0,-32,z] if axis == "Y" else [-32,0,z]
    cylinder(body, f"Articulation clearance at {z}", r, 64, base, axis, "cut")


def sweep_corners(shell,axis,z,half):
    # Cut two wedges only at the sides of the joint. Its central gap stays narrow.
    for sign in (-1,1):
        sk = shell + axis + str(sign) + " rotational clearance"
        origin=[0,25,z] if axis=="Y" else [-25,0,z]
        xaxis=[1,0,0] if axis=="Y" else [0,1,0]
        feature("sketch.create",name=sk,plane={"origin":origin,"x_dir":xaxis,"y_dir":[0,0,1]})
        triangle=[[0,0],[sign*18,0],[sign*18,half*16.20]]
        for a,b in zip(triangle,triangle[1:]+triangle[:1]):
            feature("sketch.line",points=[a,b])
        feature("sketch.finish")
        feature("solid.extrude",name=sk,sketch=sk,distance=50,operation="cut",targets=[shell])


def lug(shell,label,axis,station,side,up):
    """A fork tongue carrying this shell down to its half of a real hinge."""
    dx = [1,0,0] if axis == "Y" and side < 0 else [-1,0,0] if axis == "Y" else [0,side,0]
    origin = [0,side*8.05,station] if axis == "Y" else [side*8.05,0,station]
    sketch = label + " lug section"
    feature("sketch.create",name=sketch,plane={"origin":origin,"x_dir":dx,"y_dir":[0,0,1]})
    feature("sketch.slot.center_to_center",p0=[0,0],p1=[0,up*17.0],width=14.6)
    feature("sketch.finish")
    feature("solid.extrude",name=label+" integral lug",sketch=sketch,distance=2.8,
            operation="join",targets=[shell])


def hinge(label, z, axis, side, half_width):
    along = [0,1,0] if axis=="Y" else [1,0,0]
    def point(axial, cross=0, rise=0):
        return [cross, axial, z+rise] if axis=="Y" else [axial, cross, z+rise]
    barrel = label + " coupling"
    cylinder(barrel,"Elastomer coupling",8.5,half_width*2,point(-half_width),axis)
    finish(barrel,"#393C3C",0.77)
    cover = label + " porcelain cheek"
    axis_out = [factor*side for factor in along]
    cylinder(cover,"Concentric joint cheek",8.0,1.45,point(side*10.85),axis_out)
    finish(cover,"#F1EBDF",.43)
    rim = label + " gasket"
    cylinder(rim,"Narrow access gasket",4.72,.32,point(side*12.30),axis_out)
    finish(rim,"#333B3B",0.70)
    cap = label + " cobalt cover"
    outer = side*12.62
    cylinder(cap,"Removable cobalt cover",4.3,0.62,point(outer),axis_out)
    for i, dist in enumerate((-2.45,2.45)):
        cylinder(cap,f"Pin-spanner socket {i+1}",.34,.72,
                 point(side*13.34,dist),[-q for q in axis_out],"cut")
    finish(cap,"#225ABD",0.32,0.20)


def build():
    feature("document.metadata.set",values={"project":"Porcelain — orthogonal self-righting robot",
            "description":"Warm white PETG FDM styling study; axes stay at Z44/Y and Z94/X. Outer surfaces are concept envelopes. Dimensions in mm."})
    # Dark ground-contact band and a gently crowned apron float the body above a thin shadow line.
    sections("Ground edge",[section(0,52,52,12.5),section(.45,54.5,54.5,12.9),
             section(1.15,56,56,13.4),section(1.95,55.6,55.6,13.0)])
    finish("Ground edge","#303333",0.78)
    sections("Stationary fairing",[
             section(2.06,55.6,55.6,13.0),section(3.5,55.8,55.8,13.0),
             section(6.9,54.1,54.1,12.6),section(8.4,50.2,50.2,12.4),
             section(9.2,39.0,39.5,10.6),section(10.4,30.0,31.8,8.6),
             section(12.8,23.1,25.8,7.4),section(17.5,19.0,22.1,6.6),
             section(24,18.8,21.8,6.4),section(34,18.8,21.8,6.4),
             section(41.3,18.8,21.8,6.4),section(43.1,18.4,21.2,6.3)])
    mouth("Stationary fairing","Y",44,10.08)
    sweep_corners("Stationary fairing","Y",44,-1)
    lug("Stationary fairing","Hip front","Y",44,-1,-1)
    finish("Stationary fairing","#F4EBDD",0.43)
    sections("Floating middle shell",[section(45.0,18.7,21.4,6.3),
             section(49,19.1,21.8,6.4),section(57.0,19.4,21.7,6.5),
             section(72,19.2,21.0,6.3),section(82,20.1,20.9,6.5),
             section(89,21.1,20.8,6.9),section(92.7,20.8,20.4,6.6)])
    mouth("Floating middle shell","Y",44,10.08)
    sweep_corners("Floating middle shell","Y",44,1)
    mouth("Floating middle shell","X",94,10.08)
    sweep_corners("Floating middle shell","X",94,-1)
    lug("Floating middle shell","Hip rear","Y",44,1,1)
    lug("Floating middle shell","Knee front","X",94,1,-1)
    finish("Floating middle shell","#F4EBDD",0.43)
    sections("Moving crown shell",[section(95.1,20.8,20.4,6.6),
             section(99,21.0,20.4,6.6),section(104.5,20.2,19.6,6.3,0.5),
             section(111,16.1,16.3,5.2,1.7),section(118,13.6,14.5,4.5,3.1),
             section(128,13.2,14.3,4.3,3.5),section(132,12.9,14.2,4.1,2.7),
             section(136.5,12.8,14.0,4.1,0.0),section(139.1,12.4,13.7,4.0,-1.6)])
    mouth("Moving crown shell","X",94,10.08)
    sweep_corners("Moving crown shell","X",94,1)
    cylinder("Moving crown shell","Soft cap seat",6.0,50,[-1.6,-25,142],"Y","cut")
    lug("Moving crown shell","Knee rear","X",94,-1,1)
    finish("Moving crown shell","#F4EBDD",0.43)
    hinge("Hip",44,"Y",-1,8.025)
    hinge("Knee",94,"X",1,8.025)
    cap="Contact cushion"
    cylinder(cap,"Transverse soft nose",6.0,33.6,[-1.6,-16.8,142],"Y")
    feature("solid.fillet",body=cap,name="Rolled ends",edges=[[4.4,-16.8,142],[4.4,16.8,142]],radius=2.05)
    finish(cap,"#474946",0.87)
    groups = [
        ["Stationary fairing","Ground edge","Hip porcelain cheek","Hip gasket","Hip cobalt cover"],
        ["Floating middle shell","Hip coupling","Knee porcelain cheek","Knee gasket","Knee cobalt cover"],
        ["Moving crown shell","Knee coupling","Contact cushion"],
    ]
    # The foot is fixed only for the assembly's joint preview.
    for group in groups:
        for part in group:
            feature("component.from_bodies",bodies=[part])
    feature("occurrence.ground",occurrence="Stationary fairing:1",grounded=True)
    for group in groups:
        feature("joint.rigid_group",occurrences=[n+":1" for n in group])
    for name,parent,child,z,axis in [
        ("Hip Y",groups[0][0],groups[1][0],44,[0,1,0]),
        ("Knee X",groups[1][0],groups[2][0],94,[1,0,0]),
    ]:
        feature("joint.as_built",type="revolute",name=name,a=parent+":1",b=child+":1",
                at={"occurrence":parent+":1","point":[0,0,z],"z":axis},limits=[[-80,80]])
    camera={"target":[0,0,72],"yaw":-0.86,"pitch":0.20,"distance":228,"fov":0}
    feature("view.save",name="Three quarter",camera=camera)
    studio = "Porcelain studio"
    feature("render.settings.set",name=studio,set={"camera":camera,"width":840,"height":920,
            "background":[229,227,222],"environment_intensity":1,
            "job":{"method":"gpu_path","options":{"samples":272,"denoise":True,"max_depth":5}}})
    with tempfile.TemporaryDirectory(prefix="porcelain-sc-") as tmp:
        script=Path(tmp)/"features.json"
        script.write_text(json.dumps({"commands":commands}),encoding="utf-8")
        neutral = Path(tmp)/"neutral.sc"
        subprocess.run([CLI,"run",str(script),"--save",str(neutral),"--out",str(OUT/"porcelain.step")],
                       check=True,stdout=subprocess.DEVNULL)
        def invoke(source, actions, output=None):
            results=Path(tmp)/"results.json"
            script.write_text(json.dumps({"commands":actions}),encoding="utf-8")
            subprocess.run([CLI,"run",str(script),"--in",str(source),"--results","--json-out",str(results),
                            *(["--save",str(output)] if output else [])],check=True,stdout=subprocess.DEVNULL)
            return json.loads(results.read_text())
        def call(kind,**params):
            return {"command":kind,"params":params}
        def render(source,path):
            subprocess.run([CLI,"render",str(source),"--setup",studio,"--out",str(path),"--overwrite"],
                           check=True,stdout=subprocess.DEVNULL)
        preset={"id":"NATIVE-STUDIO-011","name":studio}
        revision=invoke(neutral,[call("render.preset.resolve",**preset)])[0]["revision"]
        ground={"id":"studio_ground","center_mm":[0,0,-.15],"half_u_mm":[3200,0,0],
                "half_v_mm":[0,3200,0],"reflectance_linear":[.53,.52,.50]}
        final = OUT/"porcelain.sc"
        invoke(neutral,[call("render.preset.apply",expected_revision=revision,replace_lighting_and_environment=True,
                             replace_stage=True,**preset),
                        call("render.settings.set",name=studio,set={"stage":[ground],"exposure_ev":.22})],final)
        render(final,OUT/"porcelain.png")
        pose=[call("joint.drive",joint="Hip Y",value=35),call("joint.drive",joint="Knee X",value=-35)]
        measurement=invoke(final,pose+[call("inspect.measure")])[-1]
        boxes=[b["bbox"] for b in measurement["bodies"]]
        target=[(min(b["min"][i] for b in boxes)+max(b["max"][i] for b in boxes))/2 for i in range(3)]
        bent_camera={**camera,"target":target,"distance":218,"yaw":-1.08,"pitch":.25}
        bent=Path(tmp)/"bent.sc"
        checks=invoke(final,pose+[call("render.settings.set",name=studio,set={"camera":bent_camera}),
                                  call("inspect.interference")],bent)
        assert checks[-1]["count"]==0 and not checks[-1]["unchecked"]
        render(bent,OUT/"porcelain-bent.png")



if __name__=="__main__":
    build()
