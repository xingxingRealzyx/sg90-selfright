"""Reopen the 17-body SolidCraft assembly and check the orthogonal joint range."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ASSEMBLY = HERE.parent / 'print-fit.sc'
CLI = os.environ.get('SOLIDCRAFT_CLI') or shutil.which('solidcraft-cli') or '/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli'
FITS = {frozenset(('top','left_tip_pad')), frozenset(('top','right_tip_pad'))}


def command(kind, **params):
    return {'command':kind, 'params':params}


def verify():
    inputs = list(range(-80,81,20))
    poses = list(product(inputs, repeat=2))
    checks = [command('joint.list'),command('inspect.measure')]
    for hip,knee in poses:
        checks.extend([command('joint.drive',joint='hip',value=hip,quiet=True),
                       command('joint.drive',joint='knee',value=knee,quiet=True),
                       command('inspect.interference')])
    with tempfile.TemporaryDirectory(prefix='sg90-cover-fit-') as tmp:
        tmp=Path(tmp);script=tmp/'inspect.json';result=tmp/'result.json'
        script.write_text(json.dumps({'commands':checks}))
        subprocess.run([CLI,'run',str(script),'--in',str(ASSEMBLY),'--results','--json-out',str(result)],
                       check=True,stdout=subprocess.DEVNULL)
        joints, measurement, *res = json.loads(result.read_text())

    assert not (joints['errors'] or joints['conflicts'] or joints['floating'])
    bodies=measurement['bodies']
    assert len(bodies)==17 and all(b['closed'] for b in bodies)
    for name, axis, height in [('hip',[0,1,0],44),('knee',[1,0,0],94)]:
        joint=next(j for j in joints['joints'] if j['name']==name)
        assert joint['type']=='revolute' and joint['frame_a']=={'origin':[0,0,height],'z':axis}
    overlaps = {p:[] for p in FITS}
    for i, pose in enumerate(poses):
        a,b,test = res[3*i:3*i+3]
        assert not (a['errors'] or b['errors'] or a['conflicts'] or b['conflicts'])
        assert (a['values'][0]['value'],b['values'][0]['value'])==pose
        assert test['checked']==len(bodies) and not (test['truncated'] or test['unchecked'] or test['pairs_not_checked'])
        pairs={frozenset((v['a'],v['b'])):v for v in test['interferences']}
        assert set(pairs)==FITS, (pose,pairs)
        for group,val in pairs.items():
            assert 9.68 < val['volume_mm3'] < 9.73, (pose,val)
            overlaps[group].append(val['volume_mm3'])
    report = {'assembly':'../print-fit.sc','sha256':hashlib.sha256(ASSEMBLY.read_bytes()).hexdigest(),
              'closed_solids':17, 'angles_deg_per_joint':inputs,'solved_configurations':len(poses),
              'unchecked_pairs':0,'unexpected_intersection_pairs':0,'intended_TPU_fits':[]}
    for pair,volumes in sorted(overlaps.items(), key=lambda item: sorted(item[0])):
        report['intended_TPU_fits'].append({'pair':sorted(pair),'configurations':len(volumes),
                'min_overlap_mm3':round(min(volumes),5),'max_overlap_mm3':round(max(volumes),5)})
    (HERE/'fit-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Checked 81 solved configurations; 17 solids; only the two designed TPU interference fits.')


if __name__=='__main__':
    verify()
