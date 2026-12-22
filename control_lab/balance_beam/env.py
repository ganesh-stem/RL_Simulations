import numpy as np
from lab import World

TITLE = 'Balance Beam'
TASK = 'Roll the ball onto a shifting target'
INFO = 'A motor tilts a beam with angular inertia. The target jumps every 32 ticks. The rule tilts toward the target without compensating for ball speed. Reward favors small position error and slow motion.'
ACTIONS, SCALE = 3, .5


class Env(World):
    def init(self):
        self.x = self.rng.uniform(-.7,.7,self.n)
        self.v = self.zeros()
        self.angle = self.zeros()
        self.goal = self.rng.uniform(-.72,.72,self.n)

    def inputs(self):
        return self.obs(self.x,self.v*10,self.angle*4,self.goal,self.goal-self.x)

    def rule(self):
        return 1+np.sign(self.goal-self.x)

    def step(self,a):
        self.angle = .76*self.angle+.06*(a-1)
        self.v = .93*self.v+.062*np.sin(self.angle)
        self.x += self.v
        self.v[abs(self.x)>1] *= -.45
        self.x = self.x.clip(-1,1)
        r = 1-abs(self.x-self.goal)-2*abs(self.v)
        if self.t%32==31:
            self.goal = self.rng.uniform(-.72,.72,self.n)
        return r
