from art import *


def draw(s,t,c):
    im,d=sky((20,31,62),(78,72,108),True)
    for x in range(0,596,31):
        h=144+67*math.cos(x)
        box(d,x,360-h,30,h,ink)
    box(d,40,14,500,332,'#21354c')
    box(d,92,18,110,322,ink)
    for j in range(6):
        y=302-52*j
        txt(d,66,y,str(j+1),19)
        d.line((212,y+22,529,y+22),'#526174',3)
        for k in range(min(9,int(s['q'][j]))):
            x=232+27*k
            disk(d,x,y-10,6,gold)
            box(d,x-6,y,12,17,'#ffa56a')
        txt(d,505,y,str(int(s['q'][j])),20,muted)
    y=302-52*s['floor']
    d.line((147,17,147,y),paper,3)
    box(d,102,y-22,90,44,c)
    d.line((147,y-22,147,y+22),ink,3)
    return im,f"Collected  {int(s['served'])}",f"Waiting  {int(sum(s['q']))}"
