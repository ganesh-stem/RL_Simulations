import numpy as np
from lab import World

TITLE = 'Floodgate'
TASK = 'Buffer storm surges without flooding downstream'
INFO = 'Choose reservoir discharge using current storage and an inflow forecast. The rule opens the gate after storage rises. Spill, high downstream discharge and deviation from target storage reduce the score.'
ACTIONS, SCALE = 4, .1


class Env(World):
    def init(self):
        self.water = self.rng.uniform(35,55,self.n)
        self.offset = self.rng.uniform(0,42,self.n)
        self.strength = self.rng.uniform(5,9,self.n)
        self.release = self.zeros()
        self.spill = self.zeros()

    def flow(self,t):
        return 1.1+self.strength*np.exp(-(((t+self.offset)%42-21)/5)**2)

    def inputs(self):
        return self.obs(self.water/80,self.flow(self.t)/10,self.flow(self.t+6)/10,
                        self.flow(self.t+12)/10)

    def rule(self):
        return np.digitize(self.water,[30,50,70])

    def step(self,a):
        self.water += self.flow(self.t)
        self.release = np.minimum(self.water,a*2.)
        self.water -= self.release
        self.spill = (self.water-80).clip(0)
        self.water -= self.spill
        return 1-abs(self.water-45)/28-3*self.spill-.9*(self.release>4)
