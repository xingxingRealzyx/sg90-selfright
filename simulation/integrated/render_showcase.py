"""Render selected, uninterrupted physical trajectories. This renderer never advances dynamics."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import hashlib
import itertools
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


W,H=1440,810
SIDE,HEADER,FOOT=330,80,58
VW,VH=W-SIDE,H-HEADER-FOOT
FPS=30
INK='#152B3A'
PAPER='#F1F2EB'
LINE='#BBCCC9'
MUTED='#526B70'
TEAL='#006E70'
ACTIVE='#D96836'
RED='#A54E3A'
DIR={'front':('向前推','+X'), 'back':('向后推','−X'), 'left':('向左推','+Y'),'right':('向右推','−Y')}
SYSTEM_FONTS='/System/Library/Fonts'


@lru_cache(maxsize=60)
def font(size,bold=False,mono=False):
    if mono:
        paths=['/System/Library/Fonts/Menlo.ttc','/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf']
    else:
        paths=[f'{SYSTEM_FONTS}/STHeiti {"Medium" if bold else "Light"}.ttc',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    return ImageFont.truetype(next(p for p in paths if Path(p).is_file()),size)


@dataclass
class Case:
    info: dict
    times: np.ndarray
    qpos: np.ndarray
    force: np.ndarray
    point: np.ndarray
    angle: np.ndarray
    substeps: tuple = ()

    @classmethod
    def read(cls,c,folder):
        src=folder/c['trace']
        if c.get('trace_sha256') and hashlib.sha256(src.read_bytes()).hexdigest()!=c['trace_sha256']:
            raise ValueError('Recorded trajectory hash mismatch: '+str(src))
        with np.load(src,allow_pickle=False) as a:
            t=a['timestamps'].astype(float)
            q=a['qpos'].astype(float)
            f=a['force_world_N'].astype(float)
            p=a['point_world_m'].astype(float)
            sub=tuple(a[k].astype(float) for k in ('force_substep_t','force_substep_world_N','force_substep_point_world_m')) if 'force_substep_t' in a else ()
            tilt=a['angle_deg'][:,0].astype(float) if 'angle_deg' in a else np.rad2deg(np.arccos(
                np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
        assert len(t)>2 and np.all(np.diff(t)>0) and t.ndim==1
        assert q.shape==(len(t),9) and p.shape==f.shape==(len(t),3)
        assert np.all(np.isfinite(q)) and np.all(np.isfinite(f))
        assert np.isfinite(p[np.linalg.norm(f,axis=1)>1e-6]).all()
        assert np.allclose(np.linalg.norm(q[:,3:7],axis=1),1,atol=.002)
        # Hemisphere consistency also allows raw traces with quaternion sign flips.
        q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1)[:,None]
        for i in range(1,len(t)):
            if q[i-1,3:7]@q[i,3:7]<0:q[i,3:7]*=-1
        if c['direction'] not in DIR: raise ValueError('Unknown push direction')
        if sub and len(sub[0]):
            assert np.all(np.diff(sub[0])>0) and sub[1].shape==sub[2].shape==(len(sub[0]),3)
        case=cls(c,t,q,f,p,tilt,sub)
        if 'outcome' not in c:raise ValueError('A reviewed physical outcome is required')
        if c['outcome']=='pass' and not (0<=c['fall_s']<c['completed_hold_s']<=t[-1]+1e-6):
            raise ValueError('A passing episode needs a verified fall and subsequent hold')
        return case

    def pulse(self):
        on=np.linalg.norm(self.force,axis=1)>1e-6
        active=np.flatnonzero(on)
        if len(active)==0:raise ValueError('A push episode needs a recorded nonzero force')
        if len(active)!=active[-1]-active[0]+1:raise ValueError('Expected one continuous force pulse')
        return self.times[active[0]],self.times[min(active[-1]+1,len(on)-1)]

    def state(self,t):
        i=int(np.clip(np.searchsorted(self.times,t,side='right')-1,0,len(self.times)-2))
        a=np.clip((t-self.times[i])/(self.times[i+1]-self.times[i]),0,1)
        q=(1-a)*self.qpos[i]+a*self.qpos[i+1]
        qa,qb=self.qpos[i,3:7],self.qpos[i+1,3:7]
        theta=np.arccos(np.clip(qa@qb,-1,1))
        if theta>1e-6:q[3:7]=(math.sin((1-a)*theta)*qa+math.sin(a*theta)*qb)/math.sin(theta)
        q[3:7]/=np.linalg.norm(q[3:7])
        # Only active samples define the forward physical forcing interval.
        f,p=self.force[i],self.point[i].copy()
        if np.linalg.norm(f)>1e-6:
            if self.substeps and len(self.substeps[0]):
                st,sf,sp=self.substeps
                k=int(np.clip(np.searchsorted(st,t,side='right')-1,0,len(st)-1))
                f,p=sf[k],sp[k]
            elif np.isfinite(self.point[i+1]).all():
                p=(1-a)*p+a*self.point[i+1]
        return q,f,p,float((1-a)*self.angle[i]+a*self.angle[i+1]),i

    def playback(self):
        start,end=self.pulse()
        close=self.info.get('completed_hold_s')
        last=self.times[-1] if self.info['outcome']!='pass' else min(self.times[-1],close+.58)
        first=max(self.times[0],start-.75)
        t=first
        while t<=last+1e-7:
            speed=.25 if start-.04<=t<end+.14 else 1
            yield t,speed
            t+=speed/FPS


def project(scene,world):
    eyes=scene.camera
    eye=.5*(eyes[0].pos+eyes[1].pos)
    forward=.5*(eyes[0].forward+eyes[1].forward)
    forward/=np.linalg.norm(forward)
    up=.5*(eyes[0].up+eyes[1].up)
    up/=np.linalg.norm(up)
    right=np.cross(forward,up)
    camera=eyes[0]
    focal=VH*camera.frustum_near/(camera.frustum_top-camera.frustum_bottom)
    v=np.atleast_2d(world)-eye
    depth=v@forward
    if np.any(depth<=0):raise ValueError('Part behind camera')
    return np.stack([VW/2+focal*(v@right)/depth, VH/2-focal*(v@up)/depth],axis=-1)


def force_overlay(panel,scene,point,force):
    """Project the real point and vector with the same optical frame as MuJoCo."""
    if np.linalg.norm(force)<1e-6:return
    tail,tip=project(scene,np.array([point-.068*force,point]))
    vec=tip-tail
    length=np.linalg.norm(vec)
    if length<2:return
    unit=vec/length
    side=np.array([-unit[1],unit[0]])
    head=min(25.,.38*length)
    neck=tip-head*unit
    outline=[tail+3.9*side,neck+3.9*side,neck+.45*head*side,tip,
             neck-.45*head*side,neck-3.9*side,tail-3.9*side]
    d=ImageDraw.Draw(panel)
    d.polygon([tuple(x) for x in outline],fill='#ED7034',outline='#7E351D',width=2)
    x,y=tip
    d.ellipse((x-3,y-3,x+3,y+3),fill='#F5AC68',outline='#7E351D',width=1)

def text(draw,xy,value,size,fill=INK,bold=False,mono=False,anchor=None):
    draw.text(xy,value,font=font(size,bold,mono),fill=fill,anchor=anchor)


def phase_name(c,t,force,start):
    if c.info['outcome']!='pass' and t>=c.times[-1]-.65:
        return ('未恢复站稳' if c.info.get('fall_s') is not None else '未判定倒地'),RED
    if np.linalg.norm(force)>1e-6:return '正在受推',ACTIVE
    if t<start: return '直立待推',TEAL
    if c.info['outcome']=='pass' and t>=c.info['completed_hold_s']:
        return '重新站稳',TEAL
    if c.info['outcome']=='pass' and t>=c.info['completed_hold_s']-1:
        return '站稳计时',TEAL
    if c.info.get('fall_s') is not None and t>=c.info['fall_s']:
        return '倒地后起身',TEAL
    return '失去平衡',MUTED


def plot(draw,c,t,idx):
    x0,x1,y0,y1=30,SIDE-26,474,555
    t0,_=c.pulse()
    begin=max(c.times[0],t0-.75)
    stop=c.info.get('completed_hold_s') or c.times[-1]
    stop=min(c.times[-1],stop+.58)
    points=[]
    for k in range(np.searchsorted(c.times,begin),idx+1):
        x=x0+(x1-x0)*min(1.,max(0.,(c.times[k]-begin)/(stop-begin)))
        y=y1-(y1-y0)*np.clip(c.angle[k]/180,0.,1.)
        points.append((x,y))
    draw.line((x0,y1,x1,y1),fill=LINE,width=1)
    draw.line((x0,(y0+y1)/2,x1,(y0+y1)/2),fill='#D9E0DA',width=1)
    text(draw,(x1,y0-7),'180°',13,MUTED,mono=True,anchor='ra')
    text(draw,(x1,(y0+y1)/2-16),'90°',13,MUTED,mono=True,anchor='ra')
    if len(points)>1:draw.line(points,fill=TEAL,width=3)
    if points:
        x,y=points[-1]
        draw.ellipse((x-3,y-3,x+3,y+3),fill=TEAL)


def make_frame(renderer,model,data,c,info,t,speed,cam,j,num):
    q,f,p,angle,ix=c.state(t)
    data.qpos[:]=q
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam.at(t))
    cam.check(renderer,data,t,p,f)
    stage=Image.fromarray(renderer.render())
    force_overlay(stage,renderer.scene,p,f)
    frame=Image.new('RGB',(W,H),PAPER)
    frame.paste(stage,(SIDE,HEADER))
    d=ImageDraw.Draw(frame)
    start,end=c.pulse()
    phase,col=phase_name(c,t,f,start)
    force=float(np.linalg.norm(f))
    x=29
    d.rectangle((0,0,W,HEADER-1),fill=INK)
    d.rectangle((0,H-FOOT,W,H),fill=INK)
    d.line((SIDE-1,HEADER,SIDE-1,H-FOOT),fill='#AABEBB',width=1)
    text(d,(x,20),'推倒后，自主站起',38,fill='#FAF6EC',bold=True)
    text(d,(W-26,40),'SG90  /  双轴自起杆',21,fill='#CEDEDD',anchor='rm')
    tag,axis=DIR[c.info['direction']]
    text(d,(x,111),f'试验 {j+1} / {num}     世界 {axis}',20,MUTED)
    text(d,(x-2,150),tag,57,INK,True)
    d.line((x,240,SIDE-26,240),fill=LINE,width=1)
    text(d,(x,268),'外部水平推力',22,MUTED)
    text(d,(x-2,301),f'{force:.2f}',52,ACTIVE if force else INK,mono=True)
    text(d,(x+137,327),'N',21,ACTIVE if force else MUTED,mono=True)
    text(d,(x,401),'底座倾角',22,MUTED)
    text(d,(SIDE-28,410),f'{angle:.0f}°',29,INK,mono=True,anchor='ra')
    plot(d,c,t,ix)
    d.line((x,592,SIDE-26,592),fill=LINE,width=1)
    d.ellipse((x,623,x+10,633),fill=col)
    text(d,(x+22,609),phase,28,col,bold=True)
    text(d,(x,675),f't = {t:05.2f} s',23,MUTED,mono=True)
    status='0.25× 慢放' if speed==.25 else '实时回放'
    # Right edge sits above the time scale, away from the moving experiment.
    d.rounded_rectangle((W-168,HEADER+20,W-24,HEADER+61),radius=19,fill=INK)
    text(d,(W-95,HEADER+41),status,19,'#F4F3EB',anchor='mm')
    text(d,(x,H-39),info['engine']+' 动力学',20,'#F4F3EB')
    text(d,(SIDE+25,H-39),info.get('controller','神经网络策略')+'    ·    SolidCraft 外形回放',20,'#C4D8D3')
    text(d,(W-24,H-39),f'推力脉冲 {end-start:.2f} s',19,'#C4D8D3',anchor='ra')
    return frame


class CameraRig:
    """Track the swept bounds in one continuous shot at a fixed focal length."""
    def __init__(self,c,model,data,renderer):
        self.c=c
        self.ids=np.flatnonzero(model.geom_group==1)
        if not len(self.ids):raise ValueError('Need the actual CAD display meshes in group 1')
        bb=model.geom_aabb[self.ids]
        signs=np.array(list(itertools.product((-1.,1.),repeat=3)))
        self.local=bb[:,:3,None].transpose(0,2,1)+bb[:,None,3:]*signs
        centers=[]
        for q in c.qpos:
            data.qpos[:]=q
            mj.mj_forward(model,data)
            cloud=self.cloud(data)
            centers.append(.5*(cloud.min(axis=0)+cloud.max(axis=0)))
        # A symmetric finite Gaussian follows travel without changing world
        # direction. The small temporal window suppresses solver tremor.
        sigma=.105/np.median(np.diff(c.times))
        radius=round(3*sigma)
        weights=np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
        weights/=weights.sum()
        raw=np.asarray(centers)
        self.centers=np.stack([np.convolve(np.pad(x,(radius,radius),mode='edge'),weights,'valid')
                               for x in raw.T],axis=1)
        self.cam=mj.MjvCamera()
        self.cam.azimuth=-108. if c.info['direction'] in ('front','back') else -160.
        self.cam.elevation=-27.
        self.cam.distance=.232
        self.min_margin=np.ones(4)
        play=list(c.playback())
        self.frame_count=len(play)
        self.pulse=c.pulse()
        self.arrow_times=[]
        # Reserve more than the required 5% for rasterized arrow width and the
        # slow-motion label. Validate the chosen fixed lens over *all* frames.
        for attempt in range(6):
            peak=1.
            for t,_ in play:
                q,f,p,_,_=c.state(t)
                data.qpos[:]=q
                mj.mj_forward(model,data)
                renderer.update_scene(data,camera=self.at(t))
                bounds=self.bounds(renderer.scene,data,p,f)
                peak=max(peak,(.5-bounds[0])/.427,(.5-bounds[1])/.427,
                             (.5-bounds[2])/.405,(.5-bounds[3])/.417)
            if peak<=1.00001:break
            self.cam.distance*=peak*1.025
        else:raise ValueError('Could not frame the real swept CAD envelopes')

    def cloud(self,data):
        rotations=data.geom_xmat[self.ids].reshape(-1,3,3)
        return (np.einsum('gij,gkj->gki',rotations,self.local)+data.geom_xpos[self.ids,None,:]).reshape(-1,3)

    def at(self,t):
        self.cam.lookat[:]=[np.interp(t,self.c.times,v) for v in self.centers.T]
        return self.cam

    def bounds(self,scene,data,point,force):
        pixels=project(scene,self.cloud(data))
        min_px=pixels.min(axis=0)
        max_px=pixels.max(axis=0)
        if np.linalg.norm(force)>1e-6:
            endpoints=project(scene,[point-.068*force,point])
            # Include the entire rasterised arrow head and its stroke.
            min_px=np.minimum(min_px,endpoints.min(axis=0)-13)
            max_px=np.maximum(max_px,endpoints.max(axis=0)+13)
        return np.array([min_px[0]/VW,1-max_px[0]/VW,min_px[1]/VH,1-max_px[1]/VH])

    def check(self,renderer,data,t,p,f):
        on=np.linalg.norm(f)>1e-6
        if on!=(self.pulse[0]<=t<self.pulse[1]):
            raise ValueError('Force marker disagrees with the physical pulse')
        if on:self.arrow_times.append(t)
        edges=self.bounds(renderer.scene,data,p,f)
        self.min_margin=np.minimum(self.min_margin,edges)
        if min(edges)<.05:raise ValueError(f'Insufficient stage margin: {edges}')


def studio_model(model_path):
    """Keep CAD and poses intact and light the playback as a tabletop shoot."""
    tree=ET.parse(model_path)
    root=tree.getroot()
    root.find('compiler').set('assetdir',str(model_path.resolve().parent))
    asset=root.find('asset')
    ET.SubElement(asset,'texture',name='studio_air',type='skybox',builtin='gradient',width='128',
                  height='768',rgb1='.63 .72 .75',rgb2='.76 .82 .82')
    visual=root.find('visual')
    ET.SubElement(visual,'quality',shadowsize='4096')
    head=visual.find('headlight')
    head.set('ambient','.37 .37 .37')
    head.set('diffuse','.48 .48 .47')
    head.set('specular','.12 .12 .12')
    ground=root.find(".//geom[@name='ground']")
    ground.set('rgba','.53 .57 .57 1')
    ground.set('size','0 0 .015')
    ET.SubElement(asset,'texture',name='studio_floor_texture',type='2d',builtin='checker',
                  width='64',height='64',rgb1='.86 .86 .86',rgb2='.80 .81 .81')
    ET.SubElement(asset,'material',name='studio_floor',texture='studio_floor_texture',texuniform='true',
                  texrepeat='4 4',rgba='.64 .69 .69 1',specular='.02',shininess='.03')
    ground.set('material','studio_floor')
    ground.attrib.pop('rgba',None)
    world=root.find('worldbody')
    key=world.find('light')
    key.set('pos','.32 -.24 .6')
    key.set('dir','-.35 .28 -1')
    key.set('diffuse','.57 .54 .52')
    key.set('specular','.17 .16 .15')
    ET.SubElement(world,'light',name='studio_fill',pos='-.28 .16 .35',dir='.35 -.2 -1',
                  diffuse='.20 .23 .28',specular='.06 .06 .08',directional='true',castshadow='false')
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def result_card(info,cases,photos):
    page=Image.new('RGB',(W,H),PAPER)
    d=ImageDraw.Draw(page)
    d.rectangle((0,0,W,HEADER-1),fill=INK)
    text(d,(30,20),'四向受推试验',38,'#FAF6EC',bold=True)
    text(d,(W-28,40),info['engine']+'  /  SG90',22,'#CEDEDD',anchor='rm')
    text(d,(31,125),'从倒地到重新站稳',45,INK,True)
    text(d,(33,196),'触地瞬间的真实姿态及本次恢复用时',24,MUTED)
    gap=18
    col=(W-64-3*gap)//4
    for j,(c,photo) in enumerate(zip(cases,photos)):
        x=32+j*(col+gap)
        text(d,(x,263),DIR[c.info['direction']][0],25,INK,True)
        page.paste(ImageOps.fit(photo,(col,232)),(x,315))
        duration=c.info.get('completed_hold_s')
        val=f"{duration-c.info['fall_s']:.2f} s" if c.info['outcome']=='pass' else '未恢复'
        text(d,(x,573),val,39,TEAL if c.info['outcome']=='pass' else RED,bold=True)
        text(d,(x,638),f"推力 {np.linalg.norm(c.force,axis=1).max():.2f} N",22,MUTED)
    d.rectangle((0,H-FOOT,W,H),fill=INK)
    text(d,(32,H-39),info.get('summary','每个方向展示一条实测轨迹。'),19,'#F4F3EB')
    return page


def select_episodes(report_path,trace_dir,output,controller,expected_policy=None):
    report=json.loads(report_path.read_text())
    if expected_policy is not None and report['policy_sha256']!=expected_policy:
        raise ValueError('Evaluation used a different policy checkpoint')
    output.mkdir(parents=True,exist_ok=True)
    dest=output/'traces'
    dest.mkdir(exist_ok=True)
    cases=[]
    successes=total=0
    for direction in DIR:
        rows=[r for r in report['trials'] if r['controller']=='policy' and r['case']=='push_'+direction]
        passing=[r for r in rows if r['outcome']=='success']
        successes+=len(passing)
        total+=len(rows)
        if not rows:raise ValueError('Missing push direction '+direction)
        if passing:
            target=float(np.median([r['fall_to_held_stand_s'] for r in passing]))
            row=min(passing,key=lambda r:(round(abs(r['fall_to_held_stand_s']-target),6),r['seed']))
        else:
            target=None
            row=sorted(rows,key=lambda r:r['seed'])[len(rows)//2]
        src=trace_dir/row['trace_file']
        if src.resolve()!=(dest/src.name).resolve():
            shutil.copyfile(src,dest/src.name)
        cases.append({'direction':direction,'seed':row['seed'],'trace':'traces/'+src.name,
                      'outcome':'pass' if row['outcome']=='success' else row['outcome'],
                      'fall_s':row['fall_s'],'completed_hold_s':row['completed_hold_s'],
                      'trace_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
                      'successful_trials':len(passing),'total_trials':len(rows),'median_recovery_s':target})
    floor=[r for r in report['trials'] if r['controller']=='policy' and r['case'].startswith('floor_')]
    floor_success=sum(r['outcome']=='success' for r in floor)
    info={'engine':report['engine'].split()[0],'controller':controller,
          'policy_sha256':report['policy_sha256'],'physics_model_sha256':report['model_sha256'],
          'evaluation_sha256':hashlib.sha256(report_path.read_bytes()).hexdigest(),
          'selection':'Successful episode closest to median fall-to-held time for each push direction; tie broken by smallest seed. If none succeed, show the middle seed.',
          'summary':f'四向受推 {successes}/{total} 达标   ·   地面起身 {floor_success}/{len(floor)}',
          'cases':cases}
    manifest=output/'showcase-trials.json'
    manifest.write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    return manifest


def render(manifest, model_path, output):
    info=json.loads(manifest.read_text())
    cases=[Case.read(c,manifest.parent) for c in info['cases']]
    model=studio_model(model_path)
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,VW)
    model.vis.global_.offheight=max(model.vis.global_.offheight,VH)
    data=mj.MjData(model)
    output.mkdir(parents=True,exist_ok=True)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}',
         '-framerate',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','18',
         '-pix_fmt','yuv420p','-movflags','+faststart']
    with tempfile.TemporaryDirectory(prefix='showcase-',dir=output) as tmp, mj.Renderer(model,VH,VW) as renderer:
        tmp=Path(tmp)
        ff=subprocess.Popen(cmd+[str(tmp/'showcase.mp4')],stdin=subprocess.PIPE)
        try:
            poster=None
            total=0
            photos=[]
            framing=[]
            for j,c in enumerate(cases):
                view=CameraRig(c,model,data,renderer)
                begin,end=c.pulse()
                for t,speed in c.playback():
                    frame=make_frame(renderer,model,data,c,info,t,speed,view,j,len(cases))
                    ff.stdin.write(frame.tobytes())
                    total+=1
                    if poster is None and begin+.60*(end-begin)<=t<end:
                        poster=frame.copy()
                falling=c.info.get('fall_s')
                q,_,_,_,_=c.state(c.times[-1] if falling is None else falling)
                data.qpos[:]=q
                mj.mj_forward(model,data)
                renderer.update_scene(data,camera=view.at(c.times[-1] if falling is None else falling))
                framing.append(dict(direction=c.info['direction'],frames=view.frame_count,
                                     cad_meshes=len(view.ids),fixed_camera_distance_m=round(view.cam.distance,5),
                                     force_arrow_frames=len(view.arrow_times),
                                     first_and_last_arrow_physics_s=np.round([view.arrow_times[0],view.arrow_times[-1]],6).tolist(),
                                     minimum_fraction_left_right_top_bottom=view.min_margin.round(5).tolist()))
                photos.append(Image.fromarray(renderer.render()))
                print(c.info['direction'],total,flush=True)
            summary=result_card(info,cases,photos).tobytes()
            for _ in range(3*FPS):ff.stdin.write(summary)
            if poster is None or not total:raise ValueError('No verified force frame in showcase')
            poster.save(tmp/'poster.jpg',quality=94,subsampling=0)
            ff.stdin.close()
            if ff.wait()!=0:raise RuntimeError('H.264 encode failed')
            for name in ('showcase.mp4','poster.jpg'):
                os.replace(tmp/name,output/name)
            (output/'framing-verification.json').write_text(json.dumps({'source':'All 8 transformed bounding-box corners of every CAD display mesh plus active arrow head and tail, on every encoded physical frame. Bounds relative to the physics viewport.','min_fraction_required':.05,'presentation_summary_frames':3*FPS,'episodes':framing},indent=2)+'\n')
        finally:
            if ff.poll() is None:
                ff.kill()
                ff.wait()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path,nargs='?')
    p.add_argument('--report',type=Path)
    p.add_argument('--traces',type=Path)
    p.add_argument('--controller',default='mjlab 训练策略')
    p.add_argument('--expect-policy',help='Require this checkpoint SHA-256 in the evaluation report')
    p.add_argument('--model',type=Path,default=Path(__file__).with_name('showcase.xml'))
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[2]/'results'/'integrated')
    a=p.parse_args()
    if a.report and not a.traces:p.error('--report needs --traces')
    manifest=select_episodes(a.report,a.traces,a.output,a.controller,a.expect_policy) if a.report else a.manifest
    if manifest is None:p.error('supply a selected manifest or an evaluation report and trace directory')
    render(manifest,a.model,a.output)
