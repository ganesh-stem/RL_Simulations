import numpy as np
from lab import World

TITLE = 'Ice Guard'
TASK = 'Block eight bank shots'
INFO = 'A keeper moves vertically against pucks bouncing off the boards. The rule follows the current puck height. Each save earns five points and each miss loses five. Tracking error adds a small penalty.'
ACTIONS, SCALE = 3, .3


class Env(World):
    def init(self):
        self.keeper = self.zeros()
        self.saves = self.zeros()
        self.shot()

    def shot(self):
        self.x = self.zeros()
        self.y = self.rng.uniform(-.85,.85,self.n)
        self.v = self.rng.uniform(-.2,.2,self.n)

    def inputs(self):
        return self.obs(self.keeper,self.y,self.v*5,self.x,self.y-self.keeper)

    def rule(self):
        return 1+np.sign(self.y-self.keeper)*(abs(self.y-self.keeper)>.07)

    def step(self,a):
        if self.t and self.t%16==0:
            self.shot()
        self.keeper = np.clip(self.keeper+.14*(a-1),-.9,.9)
        self.x += 1/16
        self.y += self.v
        edge = abs(self.y)>1
        self.v[edge] *= -1
        self.y[edge] = np.sign(self.y[edge])*(2-abs(self.y[edge]))
        miss = abs(self.keeper-self.y)
        self.saves += (self.x==1)&(miss<=.22)
        return -.15*miss+(self.x==1)*(10*(miss<=.22)-5)
