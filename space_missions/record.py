"""Mission replays. All trajectories and outcomes come from saved evaluations."""
import json
import sys
from pathlib import Path
from functools import lru_cache
import subprocess
import math
import random
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).parent
titles={'mars':'MARS CANYON RALLY','europa':'EUROPA ICE SURVEY','orbital':'ORBITAL RENDEZVOUS'}
colors=['#5ff5cd','#ffb04d','#c2abff','#7dc5ff']
bg,card,white,gray='#060f20','#14243a','#f3f7fb','#a2bcd3'


@lru_cache(None)
def font(size):
    for f in ['arialbd.ttf','DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(f,size)
        except OSError:
            pass
    raise RuntimeError('Install Arial or DejaVu Sans')


def label(d,x,y,s,n=24,c=white,a='lm'):
    d.text((x,y),str(s),font=font(n),fill=c,anchor=a)


def disc(d,x,y,r,fill,edge=None,w=1):
    d.ellipse((x-r,y-r,x+r,y+r),fill,edge,w)


def relief(w,h,rng):
    z=np.zeros((h,w))
    for scale,amp in [(100,36),(40,15),(15,6),(6,3),(2,.8)]:
        a=rng.normal(size=(h//scale,w//scale)).astype('f')
        z+=amp*np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.BICUBIC))
    return z


@lru_cache(None)
def ground(name,i):
    rng=np.random.default_rng(100+i)
    w,h=(446,2400) if name=='mars' else (900,365)
    z=relief(w,h,rng)
    y,x=np.mgrid[:h,:w]
    if name=='mars':
        z+=np.maximum(0,abs(x-223)-161+z*.33)**1.2
        for _ in range(600):
            cx,cy,r=rng.integers(w),rng.integers(h),rng.integers(2,18)
            a,b=max(0,cx-2*r),min(w,cx+2*r)
            u,v=max(0,cy-2*r),min(h,cy+2*r)
            dist=np.hypot(x[u:v,a:b]-cx,y[u:v,a:b]-cy)/r
            z[u:v,a:b]+=r*(.44*np.exp(-((dist-1)/.23)**2)-np.maximum(0,1-dist**2))
        dy,dx=np.gradient(z)
        light=110+z*.25+43*np.tanh((dx+dy)*.45)
        rgb=light[:,:,None]*[1.32,.65,.42]
    elif name=='europa':
        dy,dx=np.gradient(z)
        light=90+.7*z+17*np.tanh(dx+dy)
        rgb=light[:,:,None]*[.5,1.06,1.45]
        for _ in range(20):
            ang=rng.uniform(0,math.pi)
            fault=abs((x-rng.integers(w))*math.cos(ang)+(y-rng.integers(h))*math.sin(ang)+.25*z)
            rgb+=np.exp(-fault[:,:,None]/3)*[35,74,72]
            rgb[fault<1]*=.43
    else:
        r=np.hypot(x-755,y-950)
        edge=847-r
        rgb=np.zeros((h,w,3))+[4,11,28]
        haze=np.exp(-abs(edge)/13)
        rgb+=haze[:,:,None]*[55,133,213]
        land=np.clip(55+z,10,128)[:,:,None]*[.18,.58,1.12]
        land+=np.clip(z-13,0,90)[:,:,None]*[1.65,1.42,1.03]
        rgb+=land*(edge>0)[:,:,None]
        for _ in range(360):
            xx,yy=rng.integers(w),rng.integers(h)
            if edge[yy,xx]<0:
                rgb[yy,xx]=rng.integers(110,250)
    return Image.fromarray(rgb.clip(0,255).astype('uint8'))


def vehicle(d,x,y,c,angle,ship=False):
    def pt(a,b):
        return x+a*math.cos(angle)-b*math.sin(angle),y+a*math.sin(angle)+b*math.cos(angle)
    def hull(points,col):
        d.polygon([pt(a,b) for a,b in points],col)
    if ship:
        for side in [-1,1]:
            hull([(7,0),(-17,side*20),(-11,0)],c)
        hull([(21,0),(3,10),(-17,9),(-17,-9),(3,-10)],white)
        hull([(11,0),(-2,6),(-6,0),(-2,-6)],bg)
        hull([(-17,-5),(-17,5),(-25,0)],c)
    else:
        for a in [-11,0,11]:
            for b in [-11,11]:
                disc(d,*pt(a,b),5,bg,white)
        hull([(17,-9),(17,9),(-17,9),(-17,-9)],bg)
        hull([(15,-7),(15,7),(-15,7),(-15,-7)],c)
        hull([(13,-6),(13,6),(7,6),(7,-6)],white)
        disc(d,*pt(-4,0),5,bg)


def mars(i,log,k,u,c):
    s=log[k]
    a=log[min(k+1,128)]
    across=s['y']+(a['y']-s['y'])*u
    t=k+u
    top=round(1600-t*12)
    im=ground('mars',i).crop((0,top,446,top+692))
    d=ImageDraw.Draw(im)
    gap=round(20*(1.25 if i==0 else .55))
    for j,g in enumerate(s['gates']):
        x=round(223+20*g)
        y=round(512+12*(t-16*(j+1)))
        if not -32<y<725:
            continue
        for side in [-1,1]:
            p=x+side*gap
            d.line((p,y,223+side*230,y),bg,9)
            d.line((p,y-3,223+side*230,y-3),'#ff9262',2)
            d.rectangle((p-3,y-16,p+3,y+16),white)
        d.line((x-gap+4,y,x+gap-4,y),colors[0],4)
        disc(d,25,y,16,bg)
        label(d,25,y,str(j+1),17,white,'mm')
    path=[(223+20*log[j]['y'],512+12*(t-j)) for j in range(max(0,k-14),k+1)]
    x=223+20*across
    d.line(path+[(x,512)],c,4)
    vehicle(d,x,512,c,math.atan2(-12,s['v']*20))
    gust=s['gusts'][min(7,k//16)]
    d.rounded_rectangle((13,14,222,51),8,bg)
    label(d,26,32,f'Crosswind  {gust:+.3f}',18)
    return im,f"{int(s['clean'])} gates cleared",f"Misses   {k//16-int(s['clean'])}"


def station(d,x,y):
    for a in [-1,1]:
        d.rectangle((x-26,y+a*64-38,x+26,y+a*64+38),'#355894',white,2)
        for q in range(-30,31,10):
            d.line((x-25,y+a*64+q,x+25,y+a*64+q),'#7ca2cc')
        d.line((x,y,x,y+a*100),gray,6)
    d.rounded_rectangle((x-38,y-16,x+30,y+16),6,white)
    for a in range(-25,21,15):
        d.line((x+a,y-15,x+a,y+15),gray,4)


def plane(name,i,log,k,u,c):
    s=log[k]
    nxt=log[min(128,k+1)]
    ice=name=='europa'
    im=ground(name,i).copy()
    d=ImageDraw.Draw(im)
    def xy(pos):
        x,y=pos
        return (450+19*x,182-14*y) if ice else (115+24*x,182-16*y)
    if ice:
        for j,p in enumerate(s['sites']):
            x,y=xy(p)
            fill=colors[0] if j<s['count'] else white if j==s['count'] else gray
            if j==s['count']:
                disc(d,x,y,26,None,white,3)
            disc(d,x,y,14,bg,fill,2)
            label(d,x,y,j+1,16,fill,'mm')
        left=(f"Finished at step {int(s['time'])}" if s['count']==5
              else f"Samples   {s['count']} of 5")
        right=f"Thrust   {int(s['effort'])}"
    else:
        station(d,63,182)
        for b in [-1,1]:
            d.line((115,182+b*15,827,182+b*116),'#587495',1)
        disc(d,115,182,20,None,colors[0],3)
        left='Docked' if s['hold']==4 else f"Range   {math.hypot(*s['pos']):.2f} m"
        right=f"Fuel   {int(s['fuel'])}"
    p=[a+(b-a)*u for a,b in zip(s['pos'],nxt['pos'])]
    trail=[xy(z['pos']) for z in log[:k+1]]+[xy(p)]
    d.line(trail,bg,6)
    d.line(trail,c,3)
    angle=math.atan2(-s['vel'][1],s['vel'][0]) if ice else math.pi
    vehicle(d,*xy(p),c,angle,not ice)
    return im,left,right


def values(name,result):
    mean=lambda key:np.mean(result[key])
    if name=='mars':
        return [f"{mean('gates'):.3f}",f"{mean('storm_gates'):.3f}",f"{mean('storm_offset'):.3f}"]
    if name=='europa':
        success = np.asarray(result['samples']) == 5
        steps = np.asarray(result['ticks'])[success]
        return [f"{success.mean():.1%}",
                f"{steps.mean():.2f}" if steps.size else "N/A",f"{mean('thrust'):.2f}"]
    return [str(sum(result['docked'])),f"{mean('ticks'):.1f}",f"{mean('fuel'):.1f}"]


def render(name):
    root=ROOT/name
    logs=json.loads((root/'replay.json').read_text())
    results=json.loads((root/'results.json').read_text())
    def frame(i,t):
        im=Image.new('RGB',(1920,1080),bg)
        d=ImageDraw.Draw(im)
        label(d,44,56,titles[name],42)
        label(d,1870,56,'FOSVIRTA',28,colors[0],'rm')
        k=int(t)
        mode=['Standard','Storm','Storm'][i] if name=='mars' else 'Mission'
        label(d,1010,56,f'{mode.upper()}   {i+1} OF 3',29,white,'mm')
        for j,(pilot,records) in enumerate(logs.items()):
            c=colors[j]
            if name=='mars':
                x,y,w,h=38+j*466,115,446,692
                view,l,r=mars(i,records[i],k,t-k,c)
            else:
                x,y,w,h=42+j%2*936,110+j//2*448,900,365
                view,l,r=plane(name,i,records[i],k,t-k,c)
            d.rounded_rectangle((x,y,x+w,y+h+(146 if name=='mars' else 67)),14,card)
            label(d,x+20,y+32,pilot,29,c)
            im.paste(view,(x,y+66))
            if name=='mars':
                label(d,x+16,y+797,l,22)
                label(d,x+w-16,y+797,r,21,gray,'rm')
            else:
                label(d,x+400,y+32,l,22)
                label(d,x+w-23,y+32,r,22,gray,'rm')
        note={'mars':'Clear eight gates. Storm runs have narrower gaps and stronger crosswinds.',
              'europa':'Collect the five samples in order.',
              'orbital':'Stay within 0.85 m at low speed for four steps to dock.'}[name]
        label(d,42,1034,note,26,gray)
        label(d,1870,1034,f'STEP   {k} OF 128',24,white,'rm')
        return im
    final=Image.new('RGB',(1920,1080),bg)
    d=ImageDraw.Draw(final)
    label(d,140,114,titles[name],44,colors[0])
    label(d,140,228,'256 trials per condition' if name=='mars' else '256 matched missions',52)
    heads={'mars':['Standard gates','Storm gates','Storm offset'],
           'europa':['Mission success rate','Avg. steps to finish','Avg. thrust pulses'],
           'orbital':['Dockings','Mean steps','Mean fuel']}[name]
    for x,key in zip([145,696,1092,1480],['Pilot']+heads):
        label(d,x,357,key,30,gray)
    for j,(pilot,result) in enumerate(results.items()):
        y=458+j*116
        d.rounded_rectangle((116,y-48,1790,y+48),15,card)
        label(d,145,y,pilot,36,colors[j])
        for x,value in zip([696,1092,1480],values(name,result)):
            label(d,x,y,value,36)
    label(d,140,946,'Mean gates cleared out of eight. Smaller offsets mean more precise steering.' if name=='mars'
          else 'Steps include successful missions only. Thrust usage includes all attempts.' if name=='europa'
          else 'Unfinished missions count as 128 steps. Energy use is measured in thruster pulses.',26,gray)
    final.resize((960,540)).save(root/'results.png')
    frame(0,37).save(root/'preview.png')
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
         '-r','20','-i','-','-an','-c:v','libx264','-crf','18','-preset','veryfast',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(root/'mission.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(3):
            for tick in range(256):
                proc.stdin.write(frame(i,tick/2).tobytes())
            still=frame(i,128).tobytes()
            for _ in range(24):
                proc.stdin.write(still)
        still=final.tobytes()
        for _ in range(120):
            proc.stdin.write(still)
    if proc.returncode:
        raise RuntimeError(name)
    print(name,flush=True)


if __name__=='__main__':
    for name in sys.argv[1:] or [m for m in titles if (ROOT/m/"replay.json").is_file()]:
        render(name)
