"""Common SG90 open-front service hood, in either engineering assembly frame."""
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CLI = os.environ.get('SOLIDCRAFT_CLI') or shutil.which('solidcraft-cli') or '/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli'


@dataclass
class Features:
    name: str
    commands: list = field(default_factory=list)

    def add(self, kind, **params):
        self.commands.append({'command':kind, 'params':params})


def servo_cover(name, axis, z):
    """Features in standing assembly mm. Y/44 = hip; X/94 = knee."""
    if axis not in ('X', 'Y'):
        raise ValueError('SG90 output axis must be X or Y')
    p=Features(name)
    # u spans the housing's 12.2 mm dimension, v points out along its shaft.
    # u x +Z points forwards. Motor rear v=-12.50, bracket rear v=2.60.
    def xyz(u,v,w):
        return [u,v,z+w] if axis=='Y' else [v,-u,z+w]

    def block(label, low, high, op='cut'):
        a,b=xyz(*low),xyz(*high)
        corner=[min(i,j) for i,j in zip(a,b)]
        size=[abs(i-j) for i,j in zip(a,b)]
        p.add('solid.box',name=label,corner=corner,length=size[0],width=size[1],height=size[2],
              operation=op,targets=[name])
    def hole(label,u,v,w,r,h,op):
        p.add('solid.cylinder',name=label,base=xyz(u,v,w),axis=axis,radius=r,height=h,
              operation=op,targets=[name])

    stations=[]
    for i,(v,width,height,r) in enumerate([(-15.45,13.0,23.2,2.9),(-14.8,15.55,25.6,3.15),
                                          (-13.5,16.9,27.0,3.2),(-11.3,17.1,27.1,3.15),
                                          (-2.6,17.15,27.25,2.6),(2.33,16.6,27.0,2.45)]):
        section=f'{name} shell profile {i}'
        p.add('sketch.create',name=section,plane={'origin':xyz(0,v,-5.7),
              'x_dir': [1,0,0] if axis=='Y' else [0,-1,0], 'y_dir':[0,0,1]})
        p.add('sketch.rectangle.rounded',p0=[-width/2,-height/2],p1=[width/2,height/2],radius=r)
        p.add('sketch.finish')
        stations.append({'sketch':section})
    p.add('solid.loft',name=name+' outer fairing',sections=stations,operation='new',body_name=name)

    # 0.45 mm clearance per lateral and height face; 0.6 mm axial clearance.
    # The service-cap lip picks up one original flange screw. The rectangular
    # casing indexes the hood so tightening one screw cannot twist the cap.
    hole("Retaining ear at stock mounting screw",0,.1,8.05,3.25,2.23,"join")
    block("Clearance for rectangular SG90 casing",[-6.55,-13.1,-17.65],[6.55,3.0,6.25])
    hole("M2 retaining screw",0,-.5,8.05,1.13,3.4,"cut")
    # Hand wiring can enter from below all the way from the mouth to the rear.
    block("Open lower lead slot",[-3.6,-17,-23],[3.6,3,-15.6])
    block("Rear lead exit",[-3.6,-17,-23],[3.6,-12.45,-10.9])
    # Same relief on both bodies clears the horizontal bridge under the knee.
    block("Bridge and lower mounting tab relief",[-9,-3.1,-23],[9,3,-18.45])
    for h in [-7.4,-2.9]:
        block("Optional retaining strap window",[-11,-8.7,h],[11,-5.5,h+1.7])
    # Fixed-contact hardware may vary. The two clear side lacing slots let a
    # thin retainment band be threaded around the cap before it is installed.
    p.add('material.create',name=name+' PETG',density_g_cm3=1.27,color='#F1EBDD')
    p.add('material.assign',bodies=[name],material=name+' PETG')
    p.add('appearance.assign',bodies=[name],color='#F1EBDD',
          pbr={'roughness':.55,'metallic':0,'dielectric_ior':1.53})
    return p


def orient_stl(raw,destination):
    """Rear cap face down. Preserve normal orientation and land at Z=0."""
    b=bytearray(raw.read_bytes()); count=struct.unpack_from('<I',b,80)[0]
    if len(b)!=84+count*50:
        raise ValueError('Expected binary STL')
    def rotate(x,y,z):return x,-z,y
    bounds=[math.inf]*3; maximum=[-math.inf]*3
    for i in range(count):
        start=84+50*i
        for j in range(4):
            offset=start+12*j
            v=rotate(*struct.unpack_from('<3f',b,offset));struct.pack_into('<3f',b,offset,*v)
            if j:
                bounds=[min(a,b) for a,b in zip(bounds,v)]
                maximum=[max(a,b) for a,b in zip(maximum,v)]
    for i in range(count):
        for j in (1,2,3):
            off=84+50*i+12*j
            v=struct.unpack_from('<3f',b,off)
            struct.pack_into('<3f',b,off,*[x-low for x,low in zip(v,bounds)])
    destination.write_bytes(b)
    return {'print_rotation':[[1,0,0],[0,0,-1],[0,1,0]],'print_translation_mm':[-a for a in bounds],
            'extents_mm':[round(x-y,4) for x,y in zip(maximum,bounds)],'facets':count}


def main():
    cover=servo_cover('hip_servo_shell','Y',44)
    with tempfile.TemporaryDirectory(prefix='sg90-hood-') as tmp:
        tmp=Path(tmp); source=tmp/'shell.json'
        source.write_text(json.dumps({'commands':cover.commands}))
        subprocess.run([CLI,'run',str(source),'--save',str(HERE/'servo-cover.sc'),
                        '--out',str(HERE/'servo-cover.step'),'--out',str(tmp/'assembly.stl')],
                       check=True,stdout=subprocess.DEVNULL)
        summary=orient_stl(tmp/'assembly.stl',HERE/'servo-cover.stl')
        print(json.dumps(summary,indent=2))
        (HERE/'print-frame.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
