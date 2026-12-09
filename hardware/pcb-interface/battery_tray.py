"""Battery extension for the frozen SG90 foot. Assembly coordinates, millimetres.

build_battery_parts returns the feature lists for the tray, the replacement
steel plate and the packaged battery. Existing sole is installed 8.8 mm lower.
The cell envelope is a purchased pack including its protection and folded tabs.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import subprocess
import tempfile

from verify_envelope import BODIES, CLI, FROZEN, HERE, ROBOT, TrialDocument, summarize


ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('sg90_original_frame',ROOT/'cad/build.py')
frame=importlib.util.module_from_spec(spec)
spec.loader.exec_module(frame)
TRAY='battery_tray'
WEIGHT='ballast_cable_relief'
CELL='pouch_cell'
SOLE_DROP=8.8


def cmd(kind,**params):
    return {'command':kind,'params':params}


def rounded(body,label,w,d,r,xy,z0,z1,op):
    x,y=xy
    sketch=body+' '+label
    dest={'body_name':body} if op=='new' else {'targets':[body]}
    return [cmd('sketch.create',name=sketch,plane='XY',offset=z0),
            cmd('sketch.rectangle.rounded',p0=[x-w/2,y-d/2],p1=[x+w/2,y+d/2],radius=r),
            cmd('sketch.finish'),
            cmd('solid.extrude',name=sketch+' solid',sketch=sketch,distance=z1-z0,operation=op,**dest)]


def tray_geometry():
    body=TRAY
    f=rounded(body,'outer rim',55.1,55.1,12.2,(0,0),-6.8,2.,'new')
    f+=rounded(body,'perimeter inside',51.3,51.3,10.3,(0,0),-7.2,2.4,'cut')
    # First form the four closed bridges bridging the rim. They connect its
    # screw collars and central roof without covering the rear cable entry.
    for side in (-1,1):
        x0,x1=(10.5,26.15) if side==1 else (-26.15,-10.5)
        f.append(frame.box(body,'roof-to-rim longitudinal bridge',[x0,-1.35,-6.8],[x1,1.35,2.]))
        for sy in (-1,1):
            lo,hi=(17.,21.55) if sy==1 else (-21.55,-17.)
            x0,x1=(18.0,26.3) if side==1 else (-26.3,-18.)
            f.append(frame.box(body,'screw collar lateral bridge',[x0,lo,-6.8],[x1,hi,2.]))
            f.append(frame.cyl(body,'M2 stack compression collar',[19.5*side,19.5*sy,-6.8],3.15,8.8,[0,0,1],'join'))
    f+=rounded(body,'protected pouch case',25.6,35.6,2.50,(0,0),-6.8,2.,'join')
    f+=rounded(body,'pouch pocket',22.4,32.4,1.10,(0,0),-7.40,.60,'cut')
    # Smooth, unrestricted short-edge lead exit into an external chase.
    f+=rounded(body,'rear lead chase',9.0,13.0,2.45,(0,-20.35),-6.8,2.,'join')
    f+=rounded(body,'chase underside opening',5.5,10.8,1.75,(0,-19.25),-7.2,.60,'cut')
    # Thin bonded-in-place PETG sleeve projects up through the revised steel.
    # A flange ABOVE the metal covers its raw edge without intersecting it.
    f.append(frame.cyl(body,'integral circular cable sleeve',[0,-20.65,1.70],2.35,2.58,[0,0,1],'join'))
    f+=rounded(body,'protective lips above steel',7.8,5.5,1.45,(0,-20.05),4.24,4.60,'join')
    f+=rounded(body,'two battery leads opening',3.05,3.05,1.05,(0,-20.65),-1.8,5.0,'cut')
    f+=rounded(body,'finish smooth core after chase join',22.4,32.4,1.10,(0,0),-7.40,.60,'cut')
    for sx in (-1,1):
        for sy in (-1,1):
            f.append(frame.cyl(body,'M2 through hole',[19.5*sx,19.5*sy,-7.1],1.18,9.6,[0,0,1]))
    f.append(cmd('appearance.assign',bodies=[body],color='#E9E5DB',pbr={'roughness':.6,'metallic':0.,'dielectric_ior':1.52}))
    return f


def ballast_geometry():
    f=frame.make_ballast()
    for c in f:
        p=c['params']
        if 'body_name' in p:p['body_name']=WEIGHT
        if 'targets' in p:p['targets']=[WEIGHT]
    f.append(cmd('solid.move',bodies=[WEIGHT],translate=[0,0,1.7]))
    f.append(frame.box(WEIGHT,'Open lead notch at rear edge',[-3.,-24.,1.5],[3.,-20.7,4.5],'cut'))
    f.append(frame.cyl(WEIGHT,'R3 internal cable-notch base',[0,-20.7,1.5],3.,3.,[0,0,1]))
    f.append(cmd('appearance.assign',bodies=[WEIGHT],color='#788388',pbr={'roughness':.37,'metallic':.82,'dielectric_ior':1.52}))
    return f


def build_battery_parts():
    cell=rounded(CELL,'packaged pouch',20.,30.,1.0,(0,0),-6.1,-1.1,'new')
    cell.append(cmd('appearance.assign',bodies=[CELL],color='#8896A0',pbr={'roughness':.42,'metallic':.45,'dielectric_ior':1.52}))
    return {TRAY:tray_geometry(),WEIGHT:ballast_geometry(),CELL:cell}


def stl_level(source,dest):
    data=bytearray(Path(source).read_bytes())
    n=struct.unpack_from('<I',data,80)[0]
    assert len(data)==84+50*n
    mins=[math.inf]*3
    for i in range(n):
        for j in (1,2,3):
            at=84+50*i+12*j
            x,y,z=struct.unpack_from('<3f',data,at)
            # A small projecting sleeve prevents a fully flat top. Use
            # actual as-installed floor-down orientation and a roof support
            # plan so the rim and screw bosses all begin on the bed together.
            mins=[min(a,b) for a,b in zip(mins,(x,y,z))]
    for i in range(n):
        for j in (1,2,3):
            at=84+50*i+12*j
            x,y,z=struct.unpack_from('<3f',data,at)
            struct.pack_into('<3f',data,at,x,y,z-mins[2])
    dest.write_bytes(data)


def export(parts):
    with tempfile.TemporaryDirectory(prefix='sg90-battery-export-') as tmp:
        tmp=Path(tmp)
        for name in (TRAY,WEIGHT):
            script=tmp/(name+'.json')
            script.write_text(json.dumps({'commands':parts[name]}))
            if name==TRAY:
                out=tmp/'tray.stl'
                args=['--out',str(out)]
            else:
                args=['--out',str(HERE/'ballast-cable-relief.step')]
            subprocess.run([CLI,'run',str(script),*args],check=True,stdout=subprocess.DEVNULL)
            if name==TRAY:stl_level(out,HERE/'battery-tray.stl')





def wire_route(tool, x, radius):
    """Two R3 arcs. Solid join of capsules conservatively covers each chord."""
    points=[(x,-15.0,-3.60),(x,-17.65,-3.60)]
    for i in range(1,10):
        a=i*math.pi/18
        points.append((x,-17.65-3*math.sin(a),-.60-3*math.cos(a)))
    points.append((x,-20.65,3.12))
    for i in range(1,10):
        a=i*math.pi/18
        points.append((x,-17.65-3*math.cos(a),3.12+3*math.sin(a)))
    points.append((x,-13.0,6.12))
    features={}
    for i,(a,b) in enumerate(zip(points,points[1:])):
        delta=[v-u for u,v in zip(a,b)]
        length=math.sqrt(sum(q*q for q in delta))
        unit=[v/length for v in delta]
        # 0.1 mm axial overlap at both ends exceeds r*tan(5 degrees),
        # so the individual gauge cylinders contain the curved-wire joint.
        at=[v-.10*w for v,w in zip(a,unit)]
        name=tool+' segment '+str(i)
        features[name]=[frame.cyl(name,'lead bend witness',at,radius,length+.20,unit,'new')]
    return features


def verify(parts):
    digest=hashlib.sha256(ROBOT.read_bytes()).hexdigest()
    if digest!=FROZEN:raise ValueError('Frozen input revision mismatch')
    fixed=[n for n in BODIES if n not in ('sole','ballast')]
    d=TrialDocument()
    d.add('solid.move',bodies=['sole'],translate=[0,0,-SOLE_DROP])
    for sequence in parts.values():d.commands+=sequence
    d.board('PCB',32,26,2,4.5,5.5)
    d.board('adhesive pad',32,26,2,4.,4.5)
    d.board('underside cell pad',17.6,26.5,1.,-6.8,-6.1)
    d.board('inner roof PET film',21.6,31.6,1.,.4,.6)
    d.measurement('size','inspect.measure',bodies=[TRAY,WEIGHT,CELL,'sole','ballast'])
    installed=[*fixed,'sole',TRAY,WEIGHT,CELL,'PCB','adhesive pad','underside cell pad','inner roof PET film']
    d.measurement('assembly','inspect.interference',bodies=installed)
    # Check the position and full contact of the metal against the top face
    # of each compression collar, and the screw shank below its tapped pilot.
    for sx in (-1,1):
        for sy in (-1,1):
            d.cylinder(f'M2 shank {sx} {sy}',[19.5*sx,19.5*sy,-8.79],1.,12.79,[0,0,1])
            d.overlap(f'screw_{sx}_{sy}',f'M2 shank {sx} {sy}',[TRAY,'sole',WEIGHT,CELL,'PCB'])
    d.commands+=rounded('sleeve steel insertion','Y sliding envelope',4.702,64.7,2.35,
                        (0,-50.65),2.0001,3.9999,'new')
    d.overlap('steel_lateral_capture','sleeve steel insertion',[WEIGHT])
    for lo,hi,sid in [([-27.56,-27.56,-20],[27.56,27.56,2.],'upper_stack_insert'),
                      ([-22.70,-22.70,-20],[22.70,22.70,4.],'steel_vertical_insert')]:
        d.box(sid,lo,hi)
        d.overlap(sid,sid,fixed)
    d.commands+=rounded('cable lip final insertion','upper limit',7.8,5.5,1.45,(0,-20.05),-20,4.60,'new')
    d.overlap('lip_vertical_insert','cable lip final insertion',fixed)
    d.commands+=rounded('cell bottom insertion envelope','pouch max plus tolerance',20.6,30.6,.8,(0,0),-19,-.85,'new')
    d.overlap('pouch_insertion_with_0p3mm_xy','cell bottom insertion envelope',[TRAY,WEIGHT,*fixed])
    for x in (-.55,.55):
        n='wire gauge '+str(x)
        for part,seq in wire_route(n,x,.525).items():
            d.commands+=seq
            d.overlap(part,part,[TRAY,WEIGHT,'base','sole','PCB','adhesive pad'])
    build_tier_probes(d)
    checks=d.run(ROBOT)
    bodies={b['name']:b for b in checks['size']['bodies']}
    if any(not b['closed'] or b['kernel']['shells']!=1 for b in bodies.values()):
        raise ValueError('Found a disconnected part')
    assert abs(bodies['sole']['bbox']['max'][2]+6.8)<1e-6
    report={}
    for key,r in checks.items():
        if key=='size':continue
        overlap=summarize(r)
        report[key]={'overlaps':overlap,'unchecked':len(r['unchecked'])}
    problems={k:v for k,v in report.items() if v['overlaps']}
    if problems:raise ValueError(problems)
    return {'pass':True,'frozen_robot_sha256':digest,'units':'mm',
            'features_api':'build_battery_parts() returns three named appendable SolidCraft feature lists; sole translated [0,0,-8.8]; original ballast replaced.',
            'checked_solids':len(installed),'assembly_datums':{'original_floor':0,'new_floor':-8.8,'reuse_sole_top':-6.8,
            'tray_structure':[-6.8,2.0],'protected_sleeve_top':4.6,'ballast':[2.,4.],'pcb':[4.5,5.5]},
            'pouch':{'packaged_size_xyz':[20.,30.,5.],'location_min':[-10.,-15.,-6.1],
            'location_max':[10.,15.,-1.1],'short_edge_leads':'-Y','nominal_chamber_xyz':[22.4,32.4,7.4],
            'soft_retaining_pad_including_pull_ribbon':.70,'optional_roof_film':.20,
            'effective_chamber_before_bottom_pad':7.20,'after_bottom_pad':6.50,
            'gap_to_roof_film_above_cell':1.50,'flat_petg_separating_wall':1.40,
            'lateral_gap_each_side_at_pack_faces':1.2,'fit_assumption':'Purchased 20x30x5 envelope includes folded tabs, protective circuit, wrap and seal; square-edged bounding pack tested with 0.3 mm XY expansion and rounded corners R0.8.'},
            'lead_path':{'wires':2,'jacket_od_max_each':.90,'centres_x':[-.55,.55],
            'clearance_gauge_dia_each':1.05,'minimum_nominal_centerline_bend_radius':3.,
            'arc_max_sagitta_mm':round(3*(1-math.cos(math.pi/36)),5),
            'start_centers_yz':[-15,-3.6],'board_edge_yz':[-13,6.12],
            'gland_clear_xy':[3.05,3.05],'steel_notch':{'width':6,'circular_tip_radius':3,'centre_xy':[0,-20.7]},
            'routing':'Hand feed bare ends or individual precrimped contacts separately. No connector body clears the tested route. Keep the PCB-edge termination direction aligned with +Y.'},
            'fasteners':{'count':4,'type':'M2 x 16 ISO-style countersunk; nominal under-flush-top overall length',
            'centres_xy':[[x,y] for x in (-19.5,19.5) for y in (-19.5,19.5)],
            'original_sole_clearance_dia':2.24,'tray_clearance_dia':2.36,'plate_hole_dia':2.20,
            'existing_base_pilot_dia':1.66,'approx_tip_z':7.20,'nominal_thread_engagement':3.20,
            'note':'Reuse screw pattern and original sole. Determine torque/retention from a printed coupon; pilot capacity untested.'},
            'volume_mm3':{n:round(b['volume_mm3'],4) for n,b in bodies.items()},
            'geometric_solid_petg_mass_at_1p27_g_cm3':round(bodies[TRAY]['volume_mm3']*.00127,2),
            'removed_steel_mass_g_at_7p85':round((bodies['ballast']['volume_mm3']-bodies[WEIGHT]['volume_mm3'])*.00785,3),
            'assembly_order':['Remove sole and stock steel; fit replacement steel, deburr the U-notch and bond insulated PCB to top.',
            'With the battery removed, engage the open U notch with the protective sleeve by sliding the plate in its horizontal plane from +Y toward its final position on the tray.',
            'Attach a removable nonconductive pad and an optional thin pull ribbon to the solid inner face of the sole. Pad and ribbon together are 0.70 nominal.',
            'Feed two flexible battery leads through the short-edge chase and smooth gland; terminate or mate after routing. Provide enough slack to remove the sole with the cell.',
            'Install the tray/steel/PCB assembly vertically into the base. Fit the padded sole and cell from underneath. Seat four M2 screws against the PETG bosses; the pouch stays uncaptured by screws.'],
            'checks':report,'limits':'Nominal solids and conservative continuous transfer sweeps. Bend-radius allowance must match the actual wire. No hot handling, charging design, impact/vibration, pressure, battery swelling life, adhesive, torque or physical fit was tested. Changed mass and sole height require new robot dynamics and recovery validation.'}


def build_tier_probes(d):
    probes=['battery PCB full swept clearance','battery PCB middle tier','battery PCB central tier']
    d.board(probes[0],33,27,2,4.50,7.60)
    d.box(probes[1],[-13.5,-10.5,5.5],[13.5,10.5,7.8])
    d.box(probes[2],[-9.5,-6.5,5.5],[9.5,6.5,10.5])
    for p in probes:d.overlap(p,p,[TRAY,'base',WEIGHT])
    return probes


if __name__=='__main__':
    parts=build_battery_parts()
    export(parts)
    check=verify(parts)
    (HERE/'battery-fit-check.json').write_text(json.dumps(check,indent=2,ensure_ascii=False)+'\n')
    print('Closed parts, routing, continuous assembly paths, screw passage and PCB clearances verified.')
