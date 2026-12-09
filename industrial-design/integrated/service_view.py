"""Draw the service plate from robot.sc. Only temporary display positions move."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
CLI = os.getenv('SOLIDCRAFT_CLI') or shutil.which('solidcraft-cli') or '/Applications/SolidCraft.app/Contents/MacOS/solidcraft-cli'
REGULAR = '/System/Library/Fonts/STHeiti Light.ttc'
MEDIUM = '/System/Library/Fonts/STHeiti Medium.ttc'
FONT_LINUX = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def face(size, bold=False):
    local = MEDIUM if bold else REGULAR
    return ImageFont.truetype(local if Path(local).exists() else FONT_LINUX, size)


def snapshot(source, out, size, camera, script=None):
    cmd = [CLI,'snapshot',str(script or source)]
    if script:
        cmd.extend(['--in',str(source)])
    cmd.extend(['--out',str(out),'--width',str(size[0]),'--height',str(size[1]),
                '--camera',json.dumps(camera),'--quality','fine','--no-grid','--no-axes'])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def draw_service(source, dest):
    width, height = 1480, 980
    left, right = (528, 732), (864, 732)
    ink = '#26313C'
    muted = '#4C5862'
    with tempfile.TemporaryDirectory(prefix='sg90-service-view-') as folder:
        folder=Path(folder)
        moves=[]
        for name, axis in [('hip', [0,-1,0]),('knee',[-1,0,0])]:
            for part, travel_mm in [('servo',31),('lid',64)]:
                moves.append({'occurrence':f'{name}_{part}:1',
                              'translate':[v*travel_mm for v in axis]})
        cmds=[{'command':'explode.create','params':{'name':'SG90 rear service','moves':moves}},
              {'command':'explode.show','params':{'view':'SG90 rear service'}}]
        script=folder/'explode.json'
        script.write_text(json.dumps({'commands':cmds}))
        assembled=folder/'assembled.png'
        exploded=folder/'exploded.png'
        snapshot(source,assembled,left,{'target':[0,0,72],'yaw':-2.30,'pitch':.14,'distance':217,'fov':0})
        snapshot(source,exploded,right,{'target':[-10,-11,70],'yaw':.79,'pitch':.17,'distance':222,'fov':0},script)
        page=Image.new('RGB',(width,height),'#F7F7F4')
        d=ImageDraw.Draw(page)
        d.text((34,20),'正交双轴自起杆',font=face(20),fill=muted)
        d.text((31,52),'舵机检修',font=face(44,True),fill=ink)
        d.text((34,119),'装配正面',font=face(23,True),fill=ink)
        d.text((582,119),'背面拆解',font=face(23,True),fill=ink)
        for x, picture in [(34,assembled),(582,exploded)]:
            with Image.open(picture) as im:
                page.paste(im.convert('RGB'),(x,156))
        d.text((34,903),'白色为 PETG 壳体，蓝色轴盖位于舵盘侧。',font=face(19),fill=muted)
        d.text((582,903),'两只蓝色 SG90 各沿本关节轴线向后退出，白色后盖用两颗 M1.6 螺钉固定。',font=face(19),fill=muted)
        d.text((582,936),'图中展开距离用于展示，紧固件和线束从略。',font=face(17),fill=muted)
        page.save(dest)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'robot.sc')
    parser.add_argument('--out',type=Path,default=HERE/'service.png')
    args=parser.parse_args()
    draw_service(args.source,args.out)
