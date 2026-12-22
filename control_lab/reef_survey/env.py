import numpy as np
from lab import World

TITLE = 'Reef Survey'
TASK = 'Keep a survey sub three meters above the reef'
INFO = 'A sub follows a sinusoidal reef with vertical currents. It senses upcoming terrain. The rule responds to current depth error. Reward favors 3 m clearance and penalizes seabed contact and power use.'
ACTIONS, SCALE = 3, .3


class Env(World):
    def init(self):
        self.phase = self.rng.uniform(0,6.28,self.n)
        self.drift = self.rng.uniform(0,6.28,self.n)
        self.depth = self.floor(0)-3
        self.v = self.zeros()
        self.contacts = self.zeros()

    def floor(self,j):
        return 12+2.5*np.sin(.11*j+self.phase)+1.1*np.cos(.23*j+self.phase)

    def inputs(self):
        return self.obs((self.floor(self.t)-3-self.depth)/3,self.v,
                        (self.floor(self.t+6)-self.depth-3)/3,np.sin(self.drift+self.t*.18))

    def rule(self):
        return 1+np.sign(self.floor(self.t)-3-self.depth)

    def step(self,a):
        self.v = .83*self.v+.21*(a-1)+.07*np.sin(self.drift+self.t*.18)
        self.depth += self.v
        bottom = self.floor(self.t+1)
        hit = self.depth>=bottom
        self.contacts += hit
        self.depth = np.clip(self.depth,1,bottom)
        self.v[hit] = 0
        return 1-abs(bottom-self.depth-3)*.5-4*hit-.04*abs(a-1)
