"""Verify the PCB mechanical interface against the frozen SolidCraft assembly.

Coordinates are assembly millimetres. Run with Python 3 and SolidCraft CLI.
Only the temporary document receives measurement solids.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROBOT = HERE.parents[1] / 'industrial-design' / 'integrated' / 'robot.sc'
FROZEN = '3f2f8a1a4f2630903117cf07b0d79eac21edbb7d007e71813803f1005371a487'
CLI = os.getenv('SOLIDCRAFT_CLI') or shutil.which('solidcraft-cli') or '/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli'
BODIES = ['base', 'sole', 'ballast', 'hip_lid', 'hip_servo', 'middle_link',
          'hip_horn', 'hip_blue_cap', 'knee_lid', 'knee_servo', 'top_link',
          'knee_horn', 'knee_blue_cap', 'tip_tread']


class TrialDocument:
    def __init__(self):
        self.commands = []
        self.labels = {}

    def add(self, kind, **params):
        self.commands.append({'command':kind, 'params':params})

    def measurement(self, key, kind, **params):
        self.labels[key] = len(self.commands)
        self.add(kind, **params)

    def box(self, name, lo, hi):
        self.add('solid.box', name=name, body_name=name, operation='new', corner=lo,
                 length=hi[0]-lo[0], width=hi[1]-lo[1], height=hi[2]-lo[2])

    def board(self, name, w, h, r, bottom, top):
        sk = name+' profile'
        self.add('sketch.create', name=sk, plane='XY', offset=bottom)
        self.add('sketch.rectangle.rounded', p0=[-w/2,-h/2], p1=[w/2,h/2], radius=r)
        self.add('sketch.finish')
        self.add('solid.extrude', name=name, body_name=name, operation='new', sketch=sk,
                 distance=top-bottom)

    def cylinder(self, name, at, radius, length, axis):
        self.add('solid.cylinder', name=name, body_name=name, operation='new', base=at,
                 radius=radius, height=length, axis=axis)

    def overlap(self, key, name, others):
        self.measurement(key,'inspect.interference',bodies=[name,*others],
                         exclude_pairs=[[a,b] for i,a in enumerate(others) for b in others[i+1:]])

    def run(self, source):
        with tempfile.TemporaryDirectory(prefix='sg90-pcb-solidcraft-') as folder:
            cmd = Path(folder)/'commands.json'
            out = Path(folder)/'results.json'
            cmd.write_text(json.dumps({'commands':self.commands}))
            subprocess.run([CLI,'run',str(cmd),'--in',str(source),'--results','--json-out',str(out)],
                           check=True,stdout=subprocess.DEVNULL)
            results=json.loads(out.read_text())
        return {k:results[i] for k,i in self.labels.items()}


def build():
    d=TrialDocument()
    d.measurement('datum','inspect.measure',bodies=BODIES)
    d.measurement('steel_faces','model.faces',body='ballast')
    # At assembly the three adjacent layers share faces only.
    d.board('bare PCB',32,26,2,4.50,5.50)
    d.board('insulating adhesive',32,26,2,4.,4.50)
    d.overlap('board_installed','bare PCB',BODIES+['insulating adhesive'])
    d.overlap('adhesive_installed','insulating adhesive',BODIES)
    # Vertical swept volumes, from well below the detached foot to the
    # final height. The board & electronics move with the steel, the
    # grounded shell and all other parts stay put. An expanded rounded
    # rectangle bounds even an XY-diagonal ±0.5 mm registration shift.
    # Hold the arc radius at 2 mm when expanding each side to cover the
    # Minkowski sum with an axis-aligned square and the original R2 outline.
    d.board('PCB clearance sweep',33,27,2,-12,6.0)
    d.board('outer tier sweep',33,27,2,-12,7.6)
    d.box('middle tier sweep',[-13.5,-10.5,-12],[13.5,10.5,7.8])
    d.box('central tier sweep',[-9.5,-6.5,-12],[9.5,6.5,10.5])
    fixed=[b for b in BODIES if b not in ('sole','ballast')]
    for key,part in [('board_sweep','PCB clearance sweep'),('outer_sweep','outer tier sweep'),
                     ('middle_sweep','middle tier sweep'),('central_sweep','central tier sweep')]:
        d.overlap(key,part,fixed)
    # The ordered pair of expanded straight XY cylinders is a conservative
    # straight-bundle envelope. Connector bodies are intentionally absent.
    d.cylinder('external lead gauge',[0,-32,6],1.50,19.0,[0,1,0])
    d.overlap('lead_corridor','external lead gauge',BODIES)
    d.box('neck lead gauge',[-1.4,-10.8,5.5],[1.4,-8.2,24.5])
    d.overlap('neck_corridor','neck lead gauge',BODIES)
    # Even a COMPLETELY solid square fills all steel screw holes: clearance
    # of its continuous sweep proves the real, holed steel can also enter.
    # ±0.20 mm per side is allowance for steel-edge/printed-pocket offset;
    # no Z offset is added at its functional four-boss hard stop (Z=4.00).
    d.box('steel swept footprint',[-22.70,-22.70,-12],[22.70,22.70,4.00])
    d.overlap('steel_sweep','steel swept footprint',fixed)
    d.box('sole upper-stack bound',[-27.8,-27.8,-12],[27.8,27.8,2.])
    d.overlap('sole_sweep','sole upper-stack bound',fixed+['ballast'])
    # An exact shallow intersection one tenth below the steel top tests all
    # the board footprint, including areas near the retained plate holes.
    # Expanded capture also allows for the ±0.5 mm board placement window.
    d.board('support footprint',33,27,2,3.90,4.0)
    d.overlap('support_area','support footprint',['ballast'])
    # Challenge the inference with a deliberately overheight copy of each
    # envelope. Each must cut real material, confirming the limiting region.
    d.board('outer tier overheight',33,27,2,5.50,7.86)
    d.box('middle tier overheight',[-13.5,-10.5,5.5],[13.5,10.5,7.91])
    d.box('central tier overheight',[-9.5,-6.5,5.5],[9.5,6.5,10.67])
    for key,part in [('outer_limit','outer tier overheight'),('middle_limit','middle tier overheight'),
                     ('central_limit','central tier overheight')]:
        d.overlap(key,part,['base'])
    return d


def summarize(hits):
    if hits['unchecked'] or hits['pairs_not_checked'] or hits['truncated'] or hits['budget_exceeded']:
        raise ValueError('Incomplete SolidCraft intersection check')
    return [{'pair':[r['a'],r['b']], 'volume_mm3':round(r['volume_mm3'],6)}
            for r in hits['interferences']]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assembly',type=Path,default=ROBOT)
    p.add_argument('--output',type=Path,default=HERE/'fit-check.json')
    args=p.parse_args()
    digest=hashlib.sha256(args.assembly.read_bytes()).hexdigest()
    if digest!=FROZEN:raise ValueError('This specification belongs to a different assembly revision')
    result=build().run(args.assembly)
    measured={e['name']:e for e in result['datum']['bodies']}
    if set(measured)!=set(BODIES) or not all(p['closed'] and p['kernel']['shells']==1 for p in measured.values()):
        raise ValueError('Unexpected source assembly solids')
    zero=['board_installed','adhesive_installed','board_sweep','outer_sweep','middle_sweep',
          'central_sweep','lead_corridor','neck_corridor','steel_sweep','sole_sweep']
    clear={k:summarize(result[k]) for k in zero}
    if any(clear.values()):raise ValueError(clear)
    challenged={key:summarize(result[key]) for key in ('outer_limit','middle_limit','central_limit')}
    if not all(challenged.values()):raise ValueError('The ceiling challenge did not intersect in every zone')
    sup=summarize(result['support_area'])
    area=(33*27-(4-math.pi)*2**2)
    if len(sup)!=1 or abs(sup[0]['volume_mm3']-.1*area)>.001:
        raise ValueError(f'Footprint does not have full planar support: {sup}')
    top=[f for f in result['steel_faces']['faces'] if f.get('plane_normal') is not None and
         abs(f['plane_normal'][2]-1)<.0001 and abs(f['point'][2]-4)<.00001]
    if len(top)!=1:raise ValueError('Missing the single flat steel seating face at Z=4')
    tiers=[dict(name='outer',footprint='32 x 26, R2',installed_height=1.60,checked_top_z=7.60),
           dict(name='middle',footprint='26 x 20, rectangular',installed_height=1.80,checked_top_z=7.80),
           dict(name='central',footprint='18 x 12, rectangular',installed_height=4.50,checked_top_z=10.50)]
    out={'pass':True,'sha256':digest,'units':'mm unless stated','source_closed_solids':len(measured),
         'origin':'standing CAD: foot centre XY, floor Z=0; backside exit -Y',
         'board':{'width':32,'length':26,'corner_radius':2,'board_bottom_z':4.5,'board_top_z':5.5,
                  'thickness':1,'backside_components':False,'backside_copper_exposure_forbidden':True,
                  'steel_bbox':measured['ballast']['bbox'],'insulating_adhesive_nominal':.50},
         'tolerance_budget':{'combined_xy_per_side':.5,'combined_z_top':.5,
                             'steel_edge_xy_per_side':.20,'note':'Cumulative envelope. Actual tolerances must stay within this total; pad compression, PCB and solder variation count.'},
         'zones_centered_xy':tiers,'zero_intersection_checks':clear,'overheight_positive_controls':challenged,
         'steel_support':{'top_z':4,'nominal_area_mm2':round(32*26-(4-math.pi)*4,4),
            'expanded_witness_area_mm2':round(area,4),'witness_depth':.1,
            'witness_intersection_mm3':sup[0]['volume_mm3'],'top_face_area_mm2':round(top[0]['area'],4),
            'expanded_footprint_supported_fraction':1.0},
         'routing':{'rear_port_center_xz':[0,6],'existing_nominal_dia':3.8,'external_bundle_dia_max':2.5,
                    'checked_dia_including_routing_margin':3.0,'straight_corridor_y':[-32,-13],
                    'internal_servo_channel_reserved_xy':[[-1.4,-10.8],[1.4,-8.2]],
                    'internal_corridor_checked_z':[5.5,24.5],
                    'notes':'Lead bodies are ideal straight clearance gauges. Use loose wires and feed by hand; precrimped plug, solder wetting seating, strain relief, or bend radius are not verified.'},
         'installation':'Remove four screws, sole and steel before fitting. Feed wires through ports first. Install PCB bonded to steel straight upward along +Z. Seat steel on four bosses, then refit sole and screws. Sweeps continuous through all heights; intentional seating contact permitted.',
         'limits':'B-rep geometry only; no PCB stiffness, vibration/adhesion, electrical insulation, thermal limits or first-article tests.'}
    args.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(f'Passed {len(zero)} complete clearance checks and 3 overheight controls. Full supported area {area:.3f} mm2.')


if __name__=='__main__':
    main()
