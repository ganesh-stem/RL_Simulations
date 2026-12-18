import json
import math
import random
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).parent
MEDIA = ROOT / 'media'
races = json.loads((ROOT/'runs.js').read_text().split('=', 1)[1].strip().rstrip(';'))
colors = dict(ppo='#40f3ff', a2c='#ff68b3', dqn='#ffc853')
white, muted, dark = '#edf6ff', '#99acc9', '#080e20'


@lru_cache(None)
def font(size, mono):
    for name in (['consolab.ttf','DejaVuSansMono-Bold.ttf'] if mono else ['arialbd.ttf','DejaVuSans-Bold.ttf']):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError('Install DejaVu fonts')


def label(d, x, y, s, size, color=white, anchor='lm', mono=False):
    d.text((x,y), str(s), font=font(size,mono), fill=color, anchor=anchor)


def points(r, key):
    c = r['courses'][0]
    errors = [abs(x-g) for x,g in zip(c[key][r['ticks']-1::r['ticks']],c['gates'])]
    return [round(100-50*e/.18) if e <= .18 else 0 for e in errors]


scores = [{k:points(r,k) for k in colors} for r in races]
rng = random.Random(74)
stars = [(rng.randrange(584),rng.randrange(720),rng.choice([1,1,2,3])) for _ in range(160)]


@lru_cache(None)
def background(color):
    im = Image.new('RGB',(584,720),dark)
    d = ImageDraw.Draw(im)
    d.ellipse((65,-200,520,950),'#172644')
    im = im.filter(ImageFilter.GaussianBlur(105))
    d = ImageDraw.Draw(im)
    for x in range(52,540,60):
        d.line((x,0,x,720),'#203151')
    for x in [28,556]:
        d.line((x,0,x,720),color,2)
    return im


def lane(key,r,t):
    color = colors[key]
    c = r['courses'][0]
    track = [0]+c[key]
    im = background(color).copy()
    d = ImageDraw.Draw(im)
    for x,y,s in stars:
        y = (y+int(t*54*s))%720
        d.line((x,y,x,y+s*2),'#50668a',s//2+1)
    for y in range(int(t*216)%54,720,54):
        d.line((28,y,556,y),'#233558')
        for x in [9,565]:
            d.polygon([(x,y),(x+10,y),(x+10,y+22),(x,y+32)],color)
    for j,g in enumerate(c['gates']):
        y = round(520+(t-j-1)*216)
        if not -30<y<755:
            continue
        x = round(292+240*g)
        for side in [-1,1]:
            a,b = sorted((x+43*side,292+264*side))
            d.rectangle((a,y-9,b,y+9),'#39496a')
            d.line((a,y-9,b,y-9),'#8fa6c6',2)
            for p in range(a+5,b-10,18):
                d.line((p,y+7,p+9,y-7),'#1c2944',6)
            p = x+43*side
            d.rounded_rectangle((p-5,y-21,p+5,y+21),4,white)
        d.line((x-38,y,x+38,y),'#7fffd0',3)
        d.polygon([(x-6,y-14),(x+6,y-14),(x,y-6)],'#7fffd0')
        label(d,292,y-32,f'{j+1:02}',17,muted,'mm',True)

    def pos(u):
        f = max(0,min(len(track)-1,u*r['ticks']))
        i = int(f)
        return round(292+240*(track[i]+(track[min(i+1,len(track)-1)]-track[i])*(f-i)))

    glow = Image.new('RGB',im.size)
    pen = ImageDraw.Draw(glow)
    path = [(pos(t-i/216),520+i) for i in range(0,204,3)]
    pen.line(path,color,17)
    x = pos(t)
    pen.ellipse((x-36,484,x+36,556),color)
    from PIL import ImageChops
    im = ImageChops.add(im,glow.filter(ImageFilter.GaussianBlur(13)),scale=1.0)
    d = ImageDraw.Draw(im)
    for i in range(len(path)-1):
        d.line(path[i:i+2],color,max(1,9-i//7))
    angle = math.atan2(pos(t+.06)-pos(t-.06),60)*.65
    def hull(coords,fill):
        d.polygon([(x+a*math.cos(angle)-b*math.sin(angle),520+b*math.cos(angle)+a*math.sin(angle))
                   for a,b in coords],fill)
    for s in [-1,1]:
        hull([(0,-20),(s*41,26),(s*33,34),(0,16)],dark)
        hull([(s*7,-12),(s*38,25),(s*14,17)],color)
        hull([(s*24,3),(s*30,-17),(s*32,22),(s*24,19)],white)
    hull([(0,-44),(15,15),(9,29),(-9,29),(-15,15)],white)
    hull([(0,-28),(9,7),(0,15),(-9,7)],dark)
    hull([(-7,23),(7,23),(0,46)],color)
    return im


def frame(h,t,finish=False):
    r = races[h]
    im = Image.new('RGB',(1920,1080),dark)
    d = ImageDraw.Draw(im)
    label(d,52,64,'NEON  /  SLALOM',51)
    label(d,960,61,f"HEAT  0{h+1}   /   {r['name'].upper()}",31,'#b6c7eb','mm',True)
    label(d,1868,61,'FOSVIRTA   //   RL SERIES',25,muted,'rm',True)
    n = min(24,int(t))
    totals = {k:sum(sum(s[k]) for s in scores[:h])+sum(scores[h][k][:n]) for k in colors}
    for i,(k,color) in enumerate(colors.items()):
        x = 52+616*i
        d.rounded_rectangle((x,122,x+584,957),18,'#15213b')
        label(d,x+24,176,k.upper(),46,color)
        label(d,x+558,174,f'{totals[k]:,} PTS',37,white,'rm',True)
        im.paste(lane(k,r,t),(x,224))
        for j in range(24):
            fill = '#344566' if j>=n else color if scores[h][k][j] else '#ff4848'
            d.rectangle((x+j*24+6,952,x+j*24+24,960),fill)
        if n and t-n<.58:
            p = scores[h][k][n-1]
            label(d,x+292,612,'+'+str(p) if p else 'MISS',38,color if p else '#ff6262','mm',True)
    label(d,52,1017,f'GATES   {n:02} / 24',27,white,'lm',True)
    label(d,960,1017,'CENTER  +100     /     EDGE  +50     /     MISS  0',24,muted,'mm',True)
    w = r['courses'][0]['wind'][min(n,23)]
    label(d,1868,1017,f'WIND   {w*1000:+.1f}',27,white,'rm',True)
    if finish:
        d.rounded_rectangle((435,303,1485,797),28,dark,'#65789b',3)
        label(d,960,379,'FINAL STANDINGS' if h==2 else 'SERIES STANDINGS',40,white,'mm')
        for j,k in enumerate(sorted(colors,key=totals.get,reverse=True)):
            y = 479+j*112
            label(d,535,y,f'0{j+1}    {k.upper()}',43,colors[k])
            label(d,1385,y,f'{totals[k]:,} PTS',42,white,'rm',True)
    return im


if __name__ == '__main__':
    MEDIA.mkdir(exist_ok=True)
    frame(2,9.0).save(MEDIA/'race.png')
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
           '-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(MEDIA/'race.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
        for h,r in enumerate(races):
            for i in range(36*r['ticks']):
                video.stdin.write(frame(h,i/(1.5*r['ticks'])).tobytes())
            end = frame(h,24,True).tobytes()
            for _ in range(135 if h==2 else 60):
                video.stdin.write(end)
    if video.returncode:
        raise RuntimeError('Encoding failed')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','21','-t','6','-i',str(MEDIA/'race.mp4'),
                    '-vf','fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse',
                    str(MEDIA/'preview.gif')],check=True)
