import numpy as np
from lab import World

TITLE = 'Fire Watch'
TASK = 'Dispatch one helicopter across four fire zones'
INFO = 'Choose one of four zones for each water drop. Wind shifts the growth rate and a hot zone heats its eastern neighbor. The rule always attacks the hottest zone. Reward penalizes total heat and critical zones. This is an abstract resource allocation model.'
ACTIONS, SCALE = 4, .4


class Env(World):
    def init(self):
        self.heat = self.rng.uniform(.1,.6,(self.n,4))
        self.phase = self.rng.uniform(0,6,self.n)
        self.drop = np.zeros(self.n,int)
        self.damage = self.zeros()

    def growth(self):
        return .046+.043*np.sin(self.phase[:,None]+.16*self.t+np.arange(4)*1.57)

    def inputs(self):
        return self.obs(self.heat,self.growth()*10)

    def rule(self):
        return self.heat.argmax(axis=1)

    def step(self,a):
        self.drop = a
        spread = np.zeros_like(self.heat)
        spread[:,1:] = .055*(self.heat[:,:-1]>.6)
        self.heat += self.growth()+spread+.18*(self.rng.random(self.heat.shape)<.05)
        self.heat[np.arange(self.n),a] -= .29
        self.heat = self.heat.clip(0,1)
        critical = (self.heat>.75).sum(axis=1)
        self.damage += critical
        return 1-self.heat.sum(axis=1)-critical*3
