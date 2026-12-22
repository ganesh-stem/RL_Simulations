from art import *


def draw(s,t,c):
    im,d=sky((56,48,75),(236,126,72))
    mountain(d,161,'#703c43')
    mountain(d,232,'#423040',2)
    for i,v in enumerate(s['heat']):
        x=75+i*148
        for q in range(-3,4):
            z=x+q*18
            h=45+20*math.sin(z)
            d.polygon([(z-20,285),(z,285-h),(z+20,285)],'#184540')
        for j in range(-2,3):
            z=x+20*j
            h=v*(155+18*math.sin(t+j)-25*abs(j))
            d.polygon([(z-17,286),(z-9,286-h*.6),(z+7,286-h),(z+17,286)],'#ff6339')
            disk(d,z,282-h*.17,h*.16,gold)
        box(d,x-69,290,138,52,ink)
        txt(d,x,316,f'{v*100:.0f}%',24,pink if v>.75 else paper)
    x=75+148*int(s['drop'])
    for j in range(12):
        disk(d,x+14*math.sin(j),91+(t*15+17*j)%132,3,'#7beaff')
    box(d,x-29,48,62,32,c,15)
    box(d,x-56,50,35,8,c)
    disk(d,x+15,62,10,ink)
    d.line((x,48,x,34),ink,4)
    d.line((x-49,34,x+49,34),paper,4)
    return im,f"Zone  {1+int(s['drop'])}",f"Critical ticks  {int(s['damage'])}"
