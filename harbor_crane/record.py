"""Silent replay. Render the first three paired test lifts."""
import json
import math
import random
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from crane import LIMIT, DT, HOLD

ROOT = Path(__file__).parent
MEDIA = ROOT/'media'
runs = json.loads((ROOT/'replay.json').read_text())
results = json.loads((ROOT/'results.json').read_text())['results']
ink, panel, white, muted = '#07182a','#10283d','#f3f7f7','#a6bbce'
colors = ['#50ead2','#ffb655','#b4a3ff']


@lru_cache(None)
def font(size):
    for face in ['arialbd.ttf','DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(face,size)
        except OSError:
            pass
    raise RuntimeError('Install Arial or DejaVu Sans')


def text(d,x,y,s,size=24,color=white,anchor='lm'):
    d.text((x,y),s,font=font(size),anchor=anchor,fill=color)


def controller_label(d,x,y,name,size,color):
    title = 'State Feedback Controller' if name == 'Feedback' else name
    while font(size).getlength(title) > 410:
        size -= 1
    text(d,x,y,title,size,color)


def harbor(i):
    rng = random.Random(76)
    sky = Image.new('RGB',(592,440))
    d = ImageDraw.Draw(sky)
    top,bottom = [((49,71,115),(255,172,117)),((28,69,98),(145,217,215)),
                  ((36,40,88),(227,119,149))][i]
    for y in range(440):
        t = min(1,y/320)
        d.line((0,y,592,y),tuple(int(a+(b-a)*t) for a,b in zip(top,bottom)))
    d.ellipse((238,122,354,238),'#ffe3a9')
    for layer,col in enumerate(['#796d86','#414f6d','#233b54']):
        for x in range(-10,600,19):
            h = rng.randrange(10,110-20*layer)
            d.rectangle((x,320-h,x+23,330),col)
            for j in range(0,h-4,10):
                if rng.random()<.42:
                    d.line((x+4,321-h+j,x+8,321-h+j),'#ffcb8a',2)
    for x in [122,450]:
        d.line((x-24,320,x,201,x+28,320),'#33435b',6)
        d.line((x-38,241,x+81,215),'#33435b',5)
        d.line((x-38,241,x,201,x+81,215),'#33435b',2)
        d.line((x+70,219,x+70,272),'#33435b',2)
    d.rectangle((0,320,592,440),'#183f56')
    for _ in range(650):
        x,y = rng.randrange(592),rng.randrange(320,440)
        d.line((x,y,x+rng.randrange(5,42),y),rng.choice(['#365770','#1d354f','#2e5367']))
    for _ in range(70):
        x,y = rng.randrange(250,340),rng.randrange(320,432)
        d.line((x,y,x+rng.randrange(3,32),y),'#b99883')
    for x in [0,570]:
        d.rectangle((x,0,x+21,361),ink)
        d.line((x+11,6,x+11,358),'#536478',3)
    d.rectangle((0,0,592,45),ink)
    for x in range(0,592,42):
        d.line((x,30,x+21,5,x+42,30),'#597086',4)
    d.rectangle((0,34,592,42),'#e4a854')
    d.polygon([(0,351),(197,351),(164,392),(0,392)],ink)
    for row in range(2):
        for j in range(3):
            x,y = 5+j*56,326-row*26
            d.rectangle((x,y,x+53,y+23),['#b45942','#427b8a','#c59245'][(row+j)%3])
            for dx in range(4,52,6):
                d.line((x+dx,y+3,x+dx,y+20),'#453e4f')
    return sky


skies = [harbor(i) for i in range(3)]


def scene(i,j,t):
    name = list(runs)[j]
    color = colors[j]
    log = runs[name][i]
    z = min(t,len(log)-1)
    k = int(z)
    x,v,theta,omega,length,goal,wind,_,_ = [a+(b-a)*(z-k) for a,b in zip(log[k],log[min(k+1,len(log)-1)])]
    streak = log[k][7]
    locked = streak>=HOLD
    status = 'SECURED' if locked else 'TIMEOUT' if k==LIMIT else 'HOLDING' if streak else 'IN MOTION'
    im = Image.new('RGB',(592,806),panel)
    d = ImageDraw.Draw(im)
    controller_label(d,24,43,name,36,color)
    text(d,568,43,f'{z*DT:.1f} s',31,white,'rm')
    view = skies[i].copy()
    g = ImageDraw.Draw(view,'RGBA')
    px = 58+x*27
    target = 58+goal*27
    cx,cy = px+27*length*math.sin(theta),66+27*length*math.cos(theta)
    g.rectangle((target-10,52,target+10,353),(92,255,216,64))
    for y in range(65,346,16):
        g.line((target,y,target,y+7),'#83ffdd',2)
    g.rectangle((target-65,342,target+65,373),ink)
    g.rectangle((target-65,342,target+65,348),'#8dffe3')
    for s in [-1,1]:
        g.rectangle((target+43*s-6,370,target+43*s+6,419),ink)
    text(g,target,362,'TARGET',17,white,'mm')
    g.rounded_rectangle((px-34,25,px+34,59),5,ink,color,3)
    for a in range(-24,22,12):
        g.line((px+a,48,px+a+7,34),color,5)
    for a in [-9,9]:
        g.line((px+a,59,cx+a,cy-26),ink,4)
        g.line((px+a,59,cx+a,cy-26),'#f4ebe1',1)
    g.line((cx-34,cy-18,cx,cy-34,cx+34,cy-18),ink,4)
    g.rounded_rectangle((cx-41,cy-19,cx+41,cy+19),3,color,ink,3)
    for a in range(-33,36,8):
        g.line((cx+a,cy-14,cx+a,cy+14),(0,0,0,85),3)
    g.polygon([(cx-7,cy+21),(cx+7,cy+21),(cx,cy+31)],white)
    im.paste(view,(0,84))
    text(d,24,565,status,24,color if status!='TIMEOUT' else '#ff877c')
    text(d,568,565,f'Hold   {streak/10:.1f} s',23,white,'rm')
    for b in range(10):
        d.rectangle((24+b*55,593,71+b*55,603),color if b<streak else '#314960')
    text(d,24,645,f'Offset   {abs(cx-target)/27:.2f} m',22)
    text(d,568,645,f'Sway   {math.degrees(theta):+.1f}°',22,white,'rm')
    d.rounded_rectangle((24,680,568,780),8,ink)
    d.line((24,730,568,730),'#3e556d')
    path = [(565-(k-p)*4,730-75*log[p][2]) for p in range(max(0,k-134),k+1)]
    if len(path)>1:
        d.line(path,color,3)
    text(d,35,697,'SWAY',14,muted)
    return im


def frame(i,t):
    im = Image.new('RGB',(1920,1080),ink)
    d = ImageDraw.Draw(im)
    text(d,45,62,'HARBOR CRANE',52)
    text(d,970,62,f'LIFT  {i+1} OF 3',32,white,'mm')
    log = max((a[i] for a in runs.values()),key=len)
    w = log[min(int(t),len(log)-1)][6]
    text(d,1870,62,f'Cable  {log[0][4]:.1f} m       Wind  {w:+.2f} m/s²',25,muted,'rm')
    for j in range(3):
        im.paste(scene(i,j,t),(44+j*620,125))
    text(d,45,1000,'Center the load and hold it steady for one second.',31)
    text(d,1870,1000,'FOSVIRTA',29,colors[0],'rm')
    return im


def summary():
    im = Image.new('RGB',(1920,1080),ink)
    d = ImageDraw.Draw(im)
    text(d,120,130,'HARBOR CRANE',34,colors[0])
    text(d,120,240,'Results across 256 test lifts',62)
    text(d,120,321,'Cable length, target position, initial sway and wind vary between lifts.',30,muted)
    for x,s in zip([154,605,1040,1425],['Controller','Secured','Mean time','Mean peak sway']):
        text(d,x,446,s,32,muted)
    for j,(name,r) in enumerate(results.items()):
        y = 556+j*128
        d.rounded_rectangle((120,y-53,1800,y+53),14,panel)
        count = sum(t<=LIMIT for t in r['ticks'])
        mean = np.minimum(r['ticks'],LIMIT).mean()*DT
        peak = np.mean(r['peak_deg'])
        controller_label(d,154,y,name,38,colors[j])
        text(d,605,y,f'{count} of 256',36)
        text(d,1040,y,f'{mean:.2f} s',36)
        text(d,1425,y,f'{peak:.1f}°',36)
    text(d,120,960,'Unfinished lifts count as 22 seconds in the average.',26,muted)
    return im


if __name__ == '__main__':
    MEDIA.mkdir(exist_ok=True)
    frame(0,37).save(MEDIA/'crane.png')
    final = summary()
    final.resize((960,540)).save(MEDIA/'results.png')
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1920x1080','-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast',
        '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(MEDIA/'crane.mp4')],
        stdin=subprocess.PIPE) as proc:
        for i in range(3):
            ticks = max(len(a[i]) for a in runs.values())-1
            for n in range(ticks*3):
                proc.stdin.write(frame(i,n/3).tobytes())
            still = frame(i,ticks).tobytes()
            for _ in range(42):
                proc.stdin.write(still)
        still = final.tobytes()
        for _ in range(195):
            proc.stdin.write(still)
    if proc.returncode:
        raise RuntimeError('Encoding failed')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','24','-t','9','-i',str(MEDIA/'crane.mp4'),
        '-vf','fps=12,scale=800:-1,split[a][b];[a]palettegen[p];[b][p]paletteuse',
        str(MEDIA/'preview.gif')],check=True)
