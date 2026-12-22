import numpy as np
from lab import World

TITLE = 'Sky Lift'
TASK = 'Collect waiting passengers on six floors'
INFO = 'An express lift moves one floor or opens its doors to collect up to six riders. Collected riders exit the queue immediately. Demand shifts between upper and lower floors. The rule heads to the longest queue. Reward counts riders collected minus waiting and movement costs.'
ACTIONS, SCALE = 3, .25


class Env(World):
    def init(self):
        self.floor = self.rng.integers(0,6,self.n)
        self.q = self.rng.poisson(.7,(self.n,6))
        self.served = self.zeros()
        self.bias = self.rng.uniform(0,6,self.n)
        self.rows = np.arange(self.n)

    def inputs(self):
        return self.obs(self.q.clip(max=12)/8,np.eye(6)[self.floor],np.sin(self.bias+self.t*.09))

    def rule(self):
        return 1+np.sign(self.q.argmax(axis=1)-self.floor)

    def step(self,a):
        self.floor = (self.floor+a-1).clip(0,5)
        count = np.minimum(6,self.q[self.rows,self.floor])*(a==1)
        self.served += count
        self.q[self.rows,self.floor] -= count
        rates = .13+.10*np.sin(self.bias[:,None]+self.t*.09)*np.linspace(-1,1,6)
        self.q += self.rng.poisson(rates)
        return count-.12*self.q.sum(axis=1)-.05*(a!=1)
