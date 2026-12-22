from art import *


def draw(s,t,c):
    day=(t%32)/32
    im,d=sky((20,37,80),(239,141,91),True)
    if 7<=t%32<=23:
        disk(d,70+455*(day*2-7/16),185-131*math.sin((day*2-7/16)*math.pi),32,gold)
    mountain(d,197,'#754664',2)
    mountain(d,237,'#343654')
    box(d,0,260,W,100,ink)
    for j in range(3):
        for k in range(4):
            box(d,22+k*47+7*(2-j),197+j*22,44,20,'#569ed0',2)
    box(d,249,175,96,96,'#1c3047')
    d.polygon([(234,176),(297,121),(360,176)],'#ef714b')
    for j in range(2):
        box(d,260+44*j,194,26,34,gold)
    box(d,425,106,119,167,ink)
    box(d,457,97,55,10,paper)
    for i in range(8):
        box(d,435,247-i*19,99,14,c if s['charge']>=i+.5 else '#374959')
    txt(d,123,307,'SOLAR',16)
    txt(d,297,307,'DEMAND',16)
    txt(d,483,307,'STORAGE',16)
    for x,v in zip([123,297,483],[s['sun'],s['load'],s['charge']]):
        txt(d,x,333,f'{v:.1f}',21,c)
    return im,f"Grid cost  {-s['total']:.1f}",f"Price  {s['price']:.2f}"
