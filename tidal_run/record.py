"""Silent broadcast from saved trajectories and recorded wave components."""
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
MEDIA = ROOT/'media'
runs = json.loads((ROOT/'replay.json').read_text())
scores = json.loads((ROOT/'results.json').read_text())
names = ['Bearing','PPO','Recurrent PPO']
colors = ['#ffbf58','#54ffdb','#dfa5ff','#9fb7cc']
dark,card,white,muted = '#061724','#102939','#f3fbff','#a6c3ce'


@lru_cache(None)
def font(size):
    for name in ['arialbd.ttf','DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            continue
    raise RuntimeError('Install Arial or DejaVu Sans')


def label(d,x,y,s,size=24,c=white,anchor='lm'):
    d.text((x,y),s,font=font(size),anchor=anchor,fill=c)


def circle(d,p,r,fill,outline=None,width=1):
    x,y = p
    d.ellipse((x-r,y-r,x+r,y+r),fill,outline,width)


class Passage:
    def __init__(self,i):
        self.i = i
        self.logs = [runs[n][i] for n in names]
        data = self.logs[0]
        self.end = max(len(r['path'])-1 for r in self.logs)
        self.goal = np.array(data['goal'])
        self.center = self.goal/2
        self.scale = 14
        self.wind,_,self.hs = data['weather']
        self.flow = data['current']
        comp = {k:np.array(v,dtype='f') for k,v in data['components'].items()}
        self.omega = comp['omega']
        y,x = np.arange(620,dtype='f'),np.arange(592,dtype='f')
        x = (x-296)/self.scale+self.center[0]
        y = (310-y)/self.scale+self.center[1]
        # Separate the two axes and soften short waves before sampling.
        k = comp['wavenumber']
        amp = comp['amplitude']*np.exp(-.5*(3*k/self.scale)**2)
        self.xwaves = np.exp(1j*np.outer(k*comp['direction_x'],x))
        self.ywaves = amp*np.exp(1j*(np.outer(y,k*comp['direction_y'])+comp['phase']))
        self.palette = np.array([[4,34,59],[5,58,82],[8,85,107],[20,121,136],
                                 [71,167,171],[155,213,209],[238,255,250]])
        self.lut = np.stack([np.interp(np.linspace(0,6,256),range(7),p) for p in self.palette.T],1).astype('uint8')

    def xy(self,p):
        return (round(296+(p[0]-self.center[0])*self.scale),round(310-(p[1]-self.center[1])*self.scale))

    def water(self,t):
        wt = self.omega*t
        z = ((self.ywaves*np.exp(-1j*wt)) @ self.xwaves).real
        dy,dx = np.gradient(z)
        light = 88+350*z+1550*(dx-dy)
        water = Image.fromarray(self.lut[light.clip(0,255).astype('uint8')])
        d = ImageDraw.Draw(water,'RGBA')
        target = self.xy(self.goal)
        circle(d,target,28,(255,206,86,66),'#ffe092',3)
        circle(d,target,7,'#ff9737',white,2)
        x,y = target
        d.rounded_rectangle((x-41,y-62,x+41,y-36),7,dark)
        label(d,x,y-49,'BUOY',17,'#ffe092','mm')
        circle(d,self.xy([0,0]),9,dark,white,2)
        return water

    def boat(self,base,j,t):
        log = self.logs[j]['path']
        c = colors[j]
        im = base.copy()
        d = ImageDraw.Draw(im,'RGBA')
        k = min(int(t),len(log)-1)
        a,b = log[k],log[min(k+1,len(log)-1)]
        x,y = self.xy([u+(v-u)*(t-k) for u,v in zip(a,b)])
        angle = a[2]+math.remainder(b[2]-a[2],2*math.pi)*(t-k)
        trail = [self.xy(p) for p in log[:k+1]]+[(x,y)]
        d.line(trail,dark,6)
        d.line(trail,c,3)
        def point(f,s):
            return (x+f*math.cos(angle)+s*math.sin(angle),y-f*math.sin(angle)+s*math.cos(angle))
        def hull(points,fill):
            d.polygon([point(*p) for p in points],fill)
        if 0<t<len(log)-1:
            for sign in [-1,1]:
                hull([(-6,sign*9),(-55,sign*24),(-23,sign*9)],(225,252,255,80))
                for q in range(7):
                    r = (q*7+t*5)%48
                    circle(d,point(-16-r,sign*(6+r*.24)),2,(255,255,255,140))
        hull([(28,0),(8,14),(-20,13),(-20,-13),(8,-14)],dark)
        hull([(24,0),(7,11),(-17,10),(-17,-10),(7,-11)],white)
        hull([(18,0),(7,9),(-14,8),(-14,-8),(7,-9)],c)
        hull([(9,0),(3,6),(-8,6),(-8,-6),(3,-6)],dark)
        for s in [-6,6]:
            circle(d,point(-18,s),4,dark)
        label(d,30,585,'N',18,white,'mm')
        d.polygon([(30,551),(24,568),(36,568)],white)
        d.line((478,584,548,584),white,3)
        label(d,513,565,'5 m',17,white,'mm')
        return im

    def frame(self,t):
        im = Image.new('RGB',(1920,1080),dark)
        d = ImageDraw.Draw(im)
        label(d,44,66,'TIDAL RUN',58)
        label(d,960,65,f'CROSSING  {self.i+1} OF 3',29,white,'mm')
        label(d,1870,65,'FOSVIRTA',29,colors[1],'rm')
        base = self.water(.2*t)
        for j,name in enumerate(names):
            x = 44+620*j
            log = self.logs[j]['path']
            last = len(log)-1
            d.rounded_rectangle((x,135,x+592,931),18,card)
            label(d,x+22,180,name,35,colors[j])
            label(d,x+568,180,f'{min(last,t)*.2:.1f} s',30,white,'rm')
            im.paste(self.boat(base,j,t),(x,222))
            dist = np.linalg.norm(np.array(log[min(int(t),last)][:2])-self.goal)
            label(d,x+23,886,'ARRIVED' if t>=last else 'UNDERWAY',23,colors[j])
            label(d,x+569,886,f'{dist:.1f} m to buoy',24,white,'rm')
        label(d,44,999,f'Wind   {self.wind:.1f} m/s      Current   {math.hypot(*self.flow):.2f} m/s      Wave height Hs   {self.hs:.2f} m',26,muted)
        label(d,1872,999,'Current sensor off',26,white,'rm')
        return im


def summary():
    im = Image.new('RGB',(1920,1080),dark)
    d = ImageDraw.Draw(im)
    label(d,140,124,'TIDAL RUN',38,colors[1])
    label(d,140,226,'256 crossings with hidden currents',55)
    for x,s in zip([170,895,1390],['Pilot','Buoys reached','Mean time']):
        label(d,x,355,s,30,muted)
    for j,(name,r) in enumerate(scores.items()):
        y = 450+j*118
        d.rounded_rectangle((140,y-48,1780,y+48),18,card)
        label(d,170,y,name if j<3 else 'Recurrent PPO with memory reset',33,colors[j])
        label(d,895,y,f"{r['outcome'].count(1)} of 256",34)
        label(d,1390,y,f"{np.mean(r['ticks'])*.2:.2f} s",34)
    label(d,140,951,'Missed targets count as 25.6 seconds. The last pilot forgets its history at every step.',27,muted)
    return im


if __name__=='__main__':
    MEDIA.mkdir(exist_ok=True)
    final = summary()
    final.resize((960,540)).save(MEDIA/'results.png')
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1920x1080','-r','25','-i','-','-an','-c:v','libx264','-preset','veryfast',
        '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(MEDIA/'crossings.mp4')],
        stdin=subprocess.PIPE) as proc:
        for i in range(3):
            passage = Passage(i)
            if not i:
                passage.frame(42).save(MEDIA/'boats.png')
            for k in range(passage.end*5):
                proc.stdin.write(passage.frame(k/5).tobytes())
            still = passage.frame(passage.end).tobytes()
            for _ in range(25):
                proc.stdin.write(still)
        still = final.tobytes()
        for _ in range(175):
            proc.stdin.write(still)
    if proc.returncode:
        raise RuntimeError('Encoding failed')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','3','-t','8','-i',str(MEDIA/'crossings.mp4'),
        '-vf','fps=10,scale=720:-1,split[a][b];[a]palettegen[p];[b][p]paletteuse',
        str(MEDIA/'preview.gif')],check=True)
