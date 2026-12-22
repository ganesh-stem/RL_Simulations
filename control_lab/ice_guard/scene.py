from art import *


def draw(s,t,c):
    im,d=sky((185,220,233),(228,245,250))
    for x,col in [(170,'#5d97c4'),(298,'#d9808d'),(432,'#5d97c4')]:
        d.line((x,0,x,360),col,4)
    disk(d,298,180,72,None,'#82b2c8',3)
    disk(d,298,180,8,'#82b2c8')
    for y in (83,277):
        for x in (91,502):
            disk(d,x,y,39,None,'#d49da9',2)
            disk(d,x,y,5,'#d49da9')
    d.rounded_rectangle((6,9,588,350),35,None,ink,6)
    box(d,535,96,60,168,'#af4756')
    box(d,539,105,58,150,'#fcfcfc')
    y=180+150*s['keeper']
    box(d,514,y-36,22,72,ink,9)
    box(d,518,y-31,14,62,c,6)
    x,y=37+476*s['x'],180+150*s['y']
    disk(d,x,y,13,ink,paper,2)
    return im,f"Saves  {int(s['saves'])}",f"Shot  {min(8,max(1,math.ceil(t/16)))} of 8"
