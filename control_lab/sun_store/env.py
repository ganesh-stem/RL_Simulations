import numpy as np
from lab import World

TITLE = 'Sun Store'
TASK = 'Cut grid costs with a solar battery'
INFO = 'Dispatch a battery over four days of variable sun and time-of-use prices. The rule stores excess and discharges at any deficit. Reward equals negative import and battery wear costs, with a small credit for exports.'
ACTIONS, SCALE = 3, .35


class Env(World):
    def init(self):
        self.charge = self.rng.uniform(1,5,self.n)
        self.cloud = self.rng.uniform(0,6,self.n)
        self.grid = self.zeros()
        self.weather()

    def weather(self):
        t = self.t%32
        self.sun = max(0,np.sin((t-7)*np.pi/16))*(2+.65*np.sin(self.cloud+.31*self.t))
        self.load = self.rng.uniform(.5,1,self.n)+.8*(21<=t<=27)
        self.price = self.zeros()+(.35 if t<8 else 2.4 if 21<=t<=27 else 1)

    def inputs(self):
        return self.obs(self.charge/8,self.sun/3,self.load/2,self.price/2.4,
                        self.zeros()+np.sin(self.t*np.pi/16),self.zeros()+np.cos(self.t*np.pi/16))

    def rule(self):
        return 1+np.sign(self.sun-self.load)*(abs(self.sun-self.load)>.4)

    def step(self,a):
        change = np.clip(a-1,-self.charge,8-self.charge)
        self.charge += change
        self.grid = self.load-self.sun+change
        cost = self.grid.clip(0)*self.price+self.grid.clip(max=0)*.08+.05*abs(change)
        self.t += 1
        self.weather()
        self.t -= 1
        return -cost
