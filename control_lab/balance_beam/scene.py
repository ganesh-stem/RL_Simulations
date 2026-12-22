from art import *


def draw(s,t,c):
    im,d=sky((13,36,56),(24,78,86))
    for j in range(70,560,38):
        d.line((j,74,j,285),'#245064')
    d.polygon([(298,180),(224,301),(372,301)],ink)
    box(d,185,296,226,13,'#67909b')
    a=s['angle']
    def point(x,h):
        return (298+x*238*math.cos(a)+h*math.sin(a),179+x*238*math.sin(a)-h*math.cos(a))
    d.line((*point(-1.1,0),*point(1.1,0)),paper,14)
    d.line((*point(s['goal']-.09,0),*point(s['goal']+.09,0)),aqua,18)
    x,y=point(s['goal'],64)
    txt(d,x,y,'TARGET',15,aqua)
    d.polygon([(x-7,y+12),(x+7,y+12),(x,y+21)],aqua)
    disk(d,298,179,12,ink,muted,3)
    x,y=point(s['x'],27)
    disk(d,x,y,21,c,ink,3)
    disk(d,x-6,y-6,5,paper)
    return im,f"Offset  {abs(s['goal']-s['x']):.2f}",f"Tilt  {math.degrees(a):+.1f} deg"
