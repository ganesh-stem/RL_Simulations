"""An ice skimmer collects samples from sequentially activated beacons."""
import numpy as np
from mission import World

TITLE = 'Europa Ice Survey'
RULE = 'Pursuit rule'
ACTIONS, SCALE = 9,.35


class Env(World):
    def init(self):
        self.sites = self.rng.uniform([-16,-9],[16,9],(self.n,5,2))
        self.pos = np.zeros((self.n,2))
        self.vel = np.zeros_like(self.pos)
        self.drag = self.rng.uniform(.90,.98,self.n)
        self.count = np.zeros(self.n,int)
        self.effort = self.zeros()
        self.time = self.zeros()

    def delta(self):
        return self.sites[np.arange(self.n),np.minimum(self.count,4)]-self.pos

    def inputs(self):
        return self.obs(self.delta()/12,self.vel,(self.drag-.94)*20)

    def rule(self):
        axis = np.sign(self.delta())*(abs(self.delta())>.35)
        return 4+axis[:,0]+3*axis[:,1]

    def step(self,a):
        active = self.count<5
        self.time += active
        thrust = np.stack([a%3-1,a//3-1],axis=1)*active[:,None]
        old = np.linalg.norm(self.delta(),axis=1)
        self.vel = (self.vel*self.drag[:,None]+thrust*.18).clip(-1,1)
        self.pos = np.clip(self.pos+self.vel*active[:,None],[-19,-12],[19,12])
        self.vel[abs(self.pos)>=[19,12]] = 0
        d = np.linalg.norm(self.delta(),axis=1)
        sample = (d<=1.35)&active
        self.count += sample
        cost = abs(thrust).sum(axis=1)
        self.effort += cost
        return old-d+sample*6-.025*cost-.08*active

    def metrics(self):
        return dict(samples=self.count,thrust=self.effort,ticks=self.time)
