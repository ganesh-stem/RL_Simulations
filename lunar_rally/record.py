"""Render a silent 1080p broadcast from the saved vehicle states."""
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).parent
media = root/'media'
data = json.loads((root/'runs.json').read_text())
runs = data['runs']
hybrid = runs['PPO + MPPI']
colors = ['#ffbd5a','#64caff','#ee98ff','#63ffbe']
bg, panel, white, gray = '#080f19','#121f2e','#f4f8ff','#adc1d2'
scale = 31
last = max(len(r['path']) for r in runs.values())-1


@lru_cache(None)
def font(size):
    for face in ['arialbd.ttf','DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(face,size)
        except OSError:
            continue
    raise RuntimeError('Install Arial or DejaVu Sans')


def label(d,x,y,s,size=24,c=white,anchor='lm'):
    d.text((x,y),str(s),font=font(size),fill=c,anchor=anchor)


def xy(p):
    return round(42+p[0]*scale),round(120+p[1]*scale)


def dot(d,p,r,fill,edge=None,w=1):
    x,y = p
    d.ellipse((x-r,y-r,x+r,y+r),fill,edge,w)


def terrain():
    rng = np.random.default_rng(13)
    h,w = 760,1370
    z = np.zeros((h,w))
    for step,amp in [(140,24),(50,12),(19,6),(7,3),(2,1.3),(1,.7)]:
        a = rng.normal(size=(h//step,w//step)).astype('f')
        z += amp*np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.BICUBIC))
    pits = [(x*scale+12,y*scale+10,scale*data['pit_radius']) for x,y in data['pits']]
    for x,y,r in [(rng.integers(w),rng.integers(h),rng.uniform(2,15)) for _ in range(380)]+pits:
        a,b = max(0,int(x-2*r)),min(w,int(x+2*r))
        u,v = max(0,int(y-2*r)),min(h,int(y+2*r))
        yy,xx = np.mgrid[u:v,a:b]
        t = np.hypot(xx-x,yy-y)/r
        z[u:v,a:b] += r*(.6*np.exp(-((t-1)/.23)**2)-1.7*np.maximum(0,1-t*t))
    dy,dx = np.gradient(z)
    shade = np.clip(51+.23*z+30*np.tanh((dx+dy)*.36),12,110)
    return Image.fromarray(np.uint8(shade[:,:,None]*[.79,.93,1.12]))


def base():
    im = Image.new('RGB',(1920,1080),bg)
    im.paste(terrain(),(30,110))
    d = ImageDraw.Draw(im)
    label(d,34,53,'LUNAR RALLY',54)
    label(d,760,55,'TEST MAP 01      24 CHECKPOINTS',23,gray)
    label(d,1890,54,'FOSVIRTA',29,colors[3],'rm')
    for x,y in data['pits']:
        dot(d,xy((x,y)),36,None,'#ff7461',3)
    course = list(map(xy,data['course'][:12]))
    for a,b in zip(course,course[1:]+course[:1]):
        for t in np.arange(.02,1,.047):
            dot(d,tuple(round(i+(j-i)*t) for i,j in zip(a,b)),2,'#aebdcb')
    for j,p in enumerate(course):
        dot(d,p,37,None,'#cad4df',2)
        dot(d,p,16,bg)
        label(d,*p,j+1,17,white,'mm')
    d.rounded_rectangle((1420,110,1890,870),20,panel)
    label(d,1446,154,'PPO + MPPI',33,colors[3])
    label(d,1446,198,'Planning horizon   1.8 s',23,gray)
    for i,(text,c) in enumerate([('PPO proposal',colors[0]),('Actual hybrid path',colors[3]),('Crater boundary','#ff7461')]):
        y = 689+45*i
        d.line((1450,y,1502,y),c,5)
        label(d,1520,y,text,23)
    label(d,1448,832,'Goal: finish with zero exposure',23,gray)
    return im


background = base()


def rover(d,p,theta,c):
    def at(a,b):
        return (p[0]+a*math.cos(theta)-b*math.sin(theta),p[1]+a*math.sin(theta)+b*math.cos(theta))
    def box(x,y,w,h,col):
        d.polygon([at(x+w*i,y+h*j) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]],col)
    for a in [-11,0,11]:
        for b in [-11,11]:
            box(a,b,5,5,bg)
            box(a,b,3,3,c)
    box(0,0,18,10,bg)
    box(0,0,16,8,c)
    box(-5,0,6,6,'#27435c')
    box(14,0,2,7,white)
    dot(d,at(3,0),4,white)


def lap_label(t):
    if t >= last:
        return 'RACE COMPLETE'
    leading = max(r['path'][min(int(t), len(r['path'])-1)][3] for r in runs.values())
    return 'LAP 2 OF 2' if leading >= 12 else 'LAP 1 OF 2'


def frame(t,done=False):
    im = background.copy()
    d = ImageDraw.Draw(im)
    label(d,480,55,lap_label(t),25,colors[3])
    label(d,1360,54,f'{t/10:05.1f} s',36,white,'rm')
    for i,((name,run),color) in enumerate(zip(runs.items(),colors)):
        path = run['path']
        j = min(int(t),len(path)-1)
        a,b = path[j],path[min(j+1,len(path)-1)]
        p = xy([u+(v-u)*(t-int(t)) for u,v in zip(a,b)])
        trail = list(map(xy,path[max(0,j-32):j+1]))+[p]
        d.line(trail,bg,7)
        d.line(trail,color,4)
        rover(d,p,a[2],color)
        x = 30+i*470
        d.rounded_rectangle((x,892,x+450,1057),16,panel)
        label(d,x+20,927,name,29,color)
        label(d,x+428,927,'FINISH' if a[3]==24 else f'{a[3]} of 24',23,white,'rm')
        label(d,x+20,974,f'Time   {min(t,len(path)-1)/10:.1f} s',24)
        label(d,x+20,1015,f'Crater exposure   {a[4]/10:.1f} s',22,'#ff8976' if a[4] else gray)
    j = min(int(t),len(hybrid['path'])-1)
    center = hybrid['path'][j]
    def local(p):
        return tuple(round(210+(p[i]-center[i])*22) for i in range(2))
    scope = Image.new('RGB',(420,420),'#091422')
    s = ImageDraw.Draw(scope)
    for k in range(0,420,42):
        s.line((0,k,420,k),'#192b3c')
        s.line((k,0,k,420),'#192b3c')
    for pit in data['pits']:
        dot(s,local(pit),25,'#45242a','#ff7461',3)
    if j<len(hybrid['forecasts']):
        dot(s,local(data['course'][center[3]]),26,None,white,2)
        s.line([(210,210)]+list(map(local,hybrid['forecasts'][j])),colors[0],8)
        s.line(list(map(local,hybrid['path'][j:j+19])),colors[3],4)
    else:
        label(s,210,145,'FINISHED',30,colors[3],'mm')
    rover(s,(210,210),center[2],colors[3])
    im.paste(scope,(1445,234))
    if done:
        d.rounded_rectangle((190,222,1240,759),24,bg,gray,2)
        label(d,246,287,'TEST MAP 01 RESULTS',42)
        label(d,246,344,'Zero exposure first, then fastest time',24,gray)
        ordered = sorted(runs,key=lambda k:(runs[k]['path'][-1][4]>0,len(runs[k]['path'])))
        for rank,k in enumerate(ordered):
            path = runs[k]['path']
            y = 421+rank*86
            label(d,250,y,f'{rank+1}    {k}',32,colors[list(runs).index(k)])
            label(d,815,y,f'{(len(path)-1)/10:.1f} s',30,white,'rm')
            label(d,1180,y,f'{path[-1][4]/10:.1f} s exposed',25,gray,'rm')
    return im


def summary():
    maps = json.loads((root/'results.json').read_text())
    im = background.copy()
    d = ImageDraw.Draw(im)
    d.rectangle((0,0,1920,1080),bg)
    label(d,150,130,'LUNAR RALLY',54)
    label(d,1760,130,'FOSVIRTA',34,colors[3],'rm')
    label(d,150,230,f'{len(maps)} unseen maps',47)
    label(d,150,302,'Each controller faced the same checkpoints and craters.',30,gray)
    for x,title in [(185,'Controller'),(695,'Mean time'),(1040,'Clean finishes'),(1440,'Min. clearance')]:
        label(d,x,420,title,31,gray)
    rows = []
    for i,k in enumerate(runs):
        scores = [m['scores'][k] for m in maps]
        clean = sum(a['checkpoints']==24 and a['min_clearance']>0 for a in scores)
        seconds = sum(a['ticks'] for a in scores)/(10*len(scores))
        rows.append((-clean,seconds,k,colors[i],min(a['min_clearance'] for a in scores)))
    for i,(neg,seconds,k,c,gap) in enumerate(sorted(rows)):
        y = 515+i*110
        d.rounded_rectangle((150,y-47,1770,y+47),14,panel)
        label(d,185,y,k,37,c)
        label(d,695,y,f'{seconds:.3f} s',36)
        label(d,1040,y,f'{-neg} of {len(maps)}',36)
        label(d,1440,y,f'{gap:.3f} m',36)
    label(d,150,982,'Clearance is the closest the rover center came to a crater edge across all test maps.',26,gray)
    return im


if __name__ == '__main__':
    media.mkdir(exist_ok=True)
    frame(167).save(media/'rally.png')
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1920x1080','-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast',
        '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(media/'rally.mp4')],
        stdin=subprocess.PIPE) as proc:
        for i in range(last*3):
            proc.stdin.write(frame(i/3).tobytes())
        finish = frame(last,True)
        end = finish.tobytes()
        for _ in range(105):
            proc.stdin.write(end)
        finish = summary()
        finish.resize((800,450)).save(media/'results.png')
        end = finish.tobytes()
        for _ in range(210):
            proc.stdin.write(end)
    if proc.returncode:
        raise RuntimeError('Video encoding failed')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','18','-t','7','-i',str(media/'rally.mp4'),
        '-vf','fps=12,scale=800:-1,split[a][b];[a]palettegen[p];[b][p]paletteuse',
        str(media/'preview.gif')],check=True)
