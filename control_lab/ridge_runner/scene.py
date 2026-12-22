from art import *


def draw(s,t,c):
    im,d=sky((54,60,113),(255,174,112))
    disk(d,414,93,54,'#ffdb9a')
    mountain(d,163,'#97647d')
    mountain(d,214,'#643f64',2)
    def road(x):
        return 183-103*math.sin(x*3)
    pts=[(x,road((x-356)/274)) for x in range(-4,604,2)]
    d.polygon([(0,360)]+pts+[(600,360)],ink)
    d.line(pts,'#e3bfa3',6)
    d.line((499,80,499,19),paper,3)
    d.polygon([(500,19),(535,31),(500,43)],aqua)
    x,y=356+s['x']*274,road(s['x'])
    a=math.atan(-309/274*math.cos(3*s['x']))
    def p(f,h):
        return (x+f*math.cos(a)+h*math.sin(a),y+f*math.sin(a)-h*math.cos(a))
    d.polygon([p(*q) for q in [(-32,9),(-30,22),(-16,25),(-8,39),(14,39),(26,24),(33,19),(33,9)]],c)
    d.polygon([p(*q) for q in [(-10,26),(-5,35),(11,35),(19,26)]],ink)
    for f in (-20,20):
        disk(d,*p(f,10),10,ink,paper,2)
    return im,('Summit reached' if s['x']>=.52 else 'Climbing'),f"Velocity  {s['v']:+.3f}"
