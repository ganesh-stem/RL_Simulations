from art import *


def draw(s,t,c):
    im,d=sky((39,70,104),(150,204,222))
    mountain(d,136,'#345973')
    mountain(d,195,'#174956',2)
    y=312-s['water']*3.15
    for i in range(50):
        x=(i*53-t*4)%560
        q=(i*17+t*13)%240
        d.line((x,q,x-3,q+12),'#99b6bf',1)
    box(d,0,y,356,360-y,'#15698a',0)
    for i in range(35):
        x=(i*37+3*t)%313
        h=y+(i*17)%(351-y)
        d.line((x,h,x+25,h),'#458eb1',2)
    d.line((0,y,361,y),'#a6efff',4)
    d.polygon([(330,41),(382,41),(446,360),(330,360)],'#51667b')
    box(d,320,27,76,24,ink)
    box(d,410,317,W-410,43,'#2795b0')
    box(d,356,257,70,41,ink)
    if s['release']>0:
        d.line([(414+q,275+q*q/235) for q in range(120)],'#7adbff',round(s['release']*4))
    for x in range(0,320,19):
        d.line((x,170,x+11,170),gold,2)
    box(d,17,138,122,28,ink)
    txt(d,78,152,'TARGET 45',15,gold)
    return im,f"Storage  {s['water']:.1f}",f"Outflow  {s['release']:.1f}"
