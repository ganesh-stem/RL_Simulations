import numpy as np
from lab import World

TITLE = 'Ridge Runner'
TASK = 'Build momentum to reach the summit'
INFO = 'The motor is too weak for a direct climb. The rule pushes with the velocity. Reward tracks gains in mechanical energy and pays a summit bonus, with a step cost while driving.'
ACTIONS, SCALE = 3, .3


class Env(World):
    def init(self):
        self.x = self.rng.uniform(-.68,-.38,self.n)
        self.v = self.rng.uniform(-.01,.01,self.n)
        self.motor = self.zeros()

    def inputs(self):
        return self.obs(self.x,self.v*25,np.cos(3*self.x),np.sin(3*self.x))

    def rule(self):
        return 2*(self.v>=0)

    def energy(self):
        return .5*self.v**2+.001*np.sin(3*self.x)

    def step(self,a):
        driving = self.x<.52
        old = self.energy()
        self.motor = (a-1)*driving
        self.v = np.clip(self.v+(.00145*self.motor-.003*np.cos(3*self.x))*driving,-.07,.07)
        self.x = np.clip(self.x+self.v*driving,-1.2,.52)
        self.v[self.x<=-1.2] = 0
        return 1800*(self.energy()-old)+driving*(8*(self.x>=.52)-.04)
