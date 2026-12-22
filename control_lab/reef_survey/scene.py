from art import *


def draw(s,t,c):
    im,d=sky((23,146,168),(4,23,54))
    def floor(x):
        k = t+(x-206)/9
        return 13+20*(12+2.5*math.sin(.11*k+s['phase'])+1.1*math.cos(.23*k+s['phase']))
    points=[(x,floor(x)) for x in range(0,600,2)]
    d.polygon([(0,360)]+points+[(600,360)],'#082838')
    d.line(points,'#2fa591',6)
    for i in range(20):
        x=(i*74-9*t)%610
        y=floor(x)
        d.line((x,y,x+4,y-11,x+1,y-19),'#52c3a2',3)
        disk(d,x+1,y-19,3,'#ff957a')
    for x in range(0,595,16):
        d.line((x,floor(x)-60,x+7,floor(x+7)-60),paper,2)
    y=13+20*s['depth']
    d.polygon([(198,y+12),(218,y+12),(241,floor(241)),(175,floor(175))],'#398896')
    for i in range(10):
        disk(d,150-i*15,y-((t+i*9)%65),2+i%3,None,muted)
    box(d,161,y-16,90,32,c,16)
    box(d,189,y-26,23,13,c)
    for x in (191,212,233):
        disk(d,x,y,7,ink,paper)
    return im,f"Depth  {s['depth']:.1f} m",f"Contacts  {int(s['contacts'])}"
