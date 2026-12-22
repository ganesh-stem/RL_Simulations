from art import *


def draw(s,t,c):
    im,d=sky((13,23,62),(175,89,90),True)
    disk(d,477,78,39,'#ffd2af')
    mountain(d,250,'#714459')
    mountain(d,282,'#402f48',2)
    box(d,0,324,W,40,ink,0)
    box(d,211,319,174,9,'#b3c6ce')
    for x in range(218,392,24):
        box(d,x,315,7,5,gold)
    y=283-s['h']*2.35
    if s['power'] and s['h']>0:
        d.polygon([(288,y+16),(308,y+16),(298,y+23+18*s['power'])],gold)
        disk(d,298,y+20,6,paper)
    for q in (-1,1):
        d.line((298,y,298+q*28,y+34),paper,4)
        d.line((298+q*20,y+34,298+q*36,y+34),ink,5)
    box(d,282,y-27,32,48,paper,9)
    disk(d,298,y-10,10,ink)
    disk(d,298,y-10,6,c)
    box(d,283,y+10,30,8,c)
    txt(d,28,29,'FUEL',15,muted,'lm')
    meter(d,28,49,130,s['fuel']/124,c)
    status = 'Descending' if s['h']>0 else ('Soft landing' if s['soft'] else 'Hard landing')
    txt(d,298,342,status,19)
    return im,f"Altitude  {s['h']:.1f} m",f"Descent  {s['v']:.1f} m/s"
