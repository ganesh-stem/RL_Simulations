"""Render individual silent videos, previews and a gallery."""
import importlib
import json
import subprocess
import sys
import numpy as np
from art import *
from lab import PROJECTS,ROOT,T


def interp(a,b,u):
    fixed = {'goal','q','phase','drop','soft','saves','mode','sent','served','contacts','damage','price','load','release'}
    out = a.copy()
    for k,v in a.items():
        if k not in fixed and isinstance(v,float):
            out[k] = v+(b[k]-v)*u
    if 'x' in a and 'keeper' in a and a['x']==1:
        out.update({k:a[k] for k in ['x','y']})
    if 'floor' in a:
        out['floor'] = a['floor']+(b['floor']-a['floor'])*u
    return out


def render(name):
    root = ROOT/name
    env = importlib.import_module(name+'.env')
    scene = importlib.import_module(name+'.scene')
    runs = json.loads((root/'replay.json').read_text())
    result = json.loads((root/'results.json').read_text())
    means = [np.mean(result[k]) for k in runs]
    colors = [aqua,'#b8a5ff','#75caff',gold]
    labels = ['PPO','A2C','DQN','Rule-based controller']
    low = min(frame['total'] for log in runs.values() for frame in log)
    high = max(frame['total'] for log in runs.values() for frame in log)
    def make(t,summary=False):
        im=Image.new('RGB',(1920,1080),ink)
        d=ImageDraw.Draw(im)
        txt(d,42,55,env.TITLE.upper(),40,paper,'lm')
        txt(d,1878,55,'FOSVIRTA',26,aqua,'rm')
        txt(d,1020,55,env.TASK,26,muted)
        if summary:
            txt(d,960,189,'Mean score across 256 matched trials',46)
            for rank,j in enumerate(sorted(range(4),key=lambda j:-means[j])):
                y=340+rank*145
                box(d,275,y-60,1370,120,'#122b42',19)
                txt(d,335,y,str(rank+1),35,muted,'lm')
                txt(d,448,y,labels[j],42,colors[j],'lm')
                txt(d,1580,y,f'{means[j]:.3f}',46,paper,'rm')
            txt(d,960,950,'Higher scores are better. The replay shows the first trial.',28,muted)
            return im
        for j,(k,log) in enumerate(runs.items()):
            x,y=42+(j%2)*930,111+(j//2)*452
            c=colors[j]
            box(d,x,y,906,432,'#122b42',16)
            txt(d,x+18,y+32,labels[j],29,c,'lm')
            s=interp(log[int(t)],log[min(int(t)+1,T)],t-int(t))
            pic,l,r=scene.draw(s,t,c)
            im.paste(pic,(x+14,y+60))
            txt(d,x+637,y+91,'SCORE',19,muted,'lm')
            txt(d,x+637,y+143,f"{s['total']:.1f}",44,c,'lm')
            txt(d,x+637,y+227,l,22,paper,'lm')
            txt(d,x+637,y+268,r,22,paper,'lm')
            box(d,x+632,y+315,252,88,ink,8)
            pts=[(x+640+236*q/T,y+393-68*(log[q]['total']-low)/max(high-low,.001))
                 for q in range(int(t)+1)]
            if len(pts)>1:
                d.line(pts,c,3)
        meter(d,42,1035,1570,t/T,aqua)
        txt(d,1878,1040,f'STEP  {int(t)} OF 128',22,muted,'rm')
        return im

    make(43).save(root/'preview.png')
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
         '-r','16','-i','-','-an','-c:v','libx264','-crf','18','-preset','veryfast',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(root/'simulation.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(T*2):
            proc.stdin.write(make(i/2).tobytes())
        for summary,n in [(False,16),(True,64)]:
            still=make(T,summary).tobytes()
            for _ in range(n):
                proc.stdin.write(still)
    if proc.returncode:
        raise RuntimeError(name)
    print(name,flush=True)


def gallery():
    im=Image.new('RGB',(1280,1800),ink)
    for j,name in enumerate(PROJECTS):
        with Image.open(ROOT/name/'preview.png') as pic:
            im.paste(pic.resize((640,360)),(j%2*640,j//2*360))
    im.save(ROOT/'gallery.png')


if __name__=='__main__':
    for name in sys.argv[1:] or PROJECTS:
        render(name)
    gallery()
