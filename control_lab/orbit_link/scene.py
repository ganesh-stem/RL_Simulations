from art import *


def draw(s,t,c):
    im,d=sky((8,18,45),(47,44,89),True)
    disk(d,55,55,26,gold)
    disk(d,298,180,138,None,'#657595',2)
    disk(d,298,180,90,'#194d86','#5bcbe5',4)
    for i in range(5):
        d.arc((224,109+i*9,372,240),22+i*58,91+i*58,'#47b89a',20)
    phase=s['phase']*math.pi/16
    x,y=298+138*math.sin(phase),180+138*math.cos(phase)
    disk(d,236,245,9,paper)
    if s['mode']==2:
        d.line((x,y,236,245),aqua,4)
    if s['mode']==1:
        d.line((x,y,298,180),gold,2)
    box(d,x-45,y-9,90,18,'#409cff')
    for i in range(8):
        d.line((x-40+i*11,y-9,x-40+i*11,y+9),ink,1)
    box(d,x-12,y-15,24,30,c)
    txt(d,32,321,'POWER',14,muted,'lm')
    meter(d,32,339,111,s['energy']/12,c)
    return im,f"Sent  {int(s['sent'])}",f"Stored  {int(s['buffer'])} of 10"
