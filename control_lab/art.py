import math
import random
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

W,H=596,360
ink='#071525'
paper='#f4f8fa'
muted='#b4c9dc'
gold='#ffd272'
aqua='#52edd0'
pink='#ff817d'


@lru_cache(None)
def font(n):
    for face in ('arialbd.ttf','DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(face,n)
        except OSError:
            continue
    raise RuntimeError('Install Arial or DejaVu Sans')


def txt(d,x,y,s,n=19,c=paper,a='mm'):
    d.text((x,y),str(s),font=font(n),fill=c,anchor=a)


def disk(d,x,y,r,c,edge=None,w=1):
    d.ellipse((x-r,y-r,x+r,y+r),c,edge,w)


def box(d,x,y,w,h,c,r=5):
    d.rounded_rectangle((x,y,x+w,y+h),r,c)


@lru_cache(None)
def gradient(top,bottom,stars=False):
    im=Image.new('RGB',(W,H))
    d=ImageDraw.Draw(im)
    for y in range(H):
        d.line((0,y,W,y),tuple(round(a+(b-a)*y/H) for a,b in zip(top,bottom)))
    if stars:
        rng=random.Random(19)
        for _ in range(120):
            disk(d,rng.randrange(W),rng.randrange(H),rng.choice([1,1,2]),'#96bbd9')
    return im


def sky(top=(12,36,67),bottom=(63,123,148),stars=False):
    im=gradient(top,bottom,stars).copy()
    return im,ImageDraw.Draw(im)


def mountain(d,y,color,shift=0):
    pts=[(x,y+30*math.sin(.014*x+shift)+17*math.cos(.039*x)) for x in range(0,610,4)]
    d.polygon([(0,H)]+pts+[(W,H)],color)


def meter(d,x,y,w,value,c):
    box(d,x,y,w,10,ink)
    if value>0:
        box(d,x,y,w*min(value,1),10,c)
