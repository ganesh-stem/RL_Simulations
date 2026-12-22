import numpy as np
from lab import World

TITLE = 'Retro Burn'
TASK = 'Land softly before running out of fuel'
INFO = 'Throttle a vertical lander under gravity. The rule brakes using stopping distance. Reward tracks a height-dependent target speed and a touchdown below 2.5 m/s. Fuel and hard impacts cost points.'
ACTIONS, SCALE = 3, .2


class Env(World):
    def init(self):
        self.h = self.rng.uniform(65,95,self.n)
        self.v = self.rng.uniform(0,5,self.n)
        self.fuel = self.rng.uniform(106,124,self.n)
        self.power = self.zeros()
        self.soft = self.zeros()

    def inputs(self):
        return self.obs(self.h/90,self.v/12,(self.v-np.minimum(12,np.sqrt(5*self.h)))/5,self.fuel/120,
                        (self.h-self.v.clip(0)**2/10)/50)

    def rule(self):
        return np.where(self.v > np.sqrt(5*self.h),2,0)

    def step(self,a):
        flying = self.h>0
        self.power = np.minimum(a,self.fuel)*flying
        self.fuel -= self.power
        self.v += (.5-.5*self.power)*flying
        dy = np.minimum(self.h,.1*self.v)
        self.h -= dy
        landed = flying & (self.h<=0)
        self.soft += landed & (self.v<=2.5)
        target = np.minimum(12,np.sqrt(5*self.h))
        return dy*.15-.005*self.power-.09*abs(self.v-target)*flying+landed*(12*(self.v<=2.5)-abs(self.v)*1.2)
