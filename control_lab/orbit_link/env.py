import numpy as np
from lab import World

TITLE = 'Orbit Link'
TASK = 'Collect images and transmit them during ground passes'
INFO = 'A satellite charges in sunlight and spends energy on imaging and radio use. Its buffer holds ten images. The rule images whenever it cannot transmit. Each delivered image earns a point. Wasted commands and depleted batteries cost points.'
ACTIONS, SCALE = 3, 1


class Env(World):
    def init(self):
        self.phase = self.rng.integers(0,32,self.n)
        self.energy = self.rng.uniform(4,10,self.n)
        self.buffer = self.zeros()
        self.sent = self.zeros()
        self.mode = self.zeros()

    def inputs(self):
        a = self.phase*np.pi/16
        return self.obs(self.energy/12,self.buffer/10,np.sin(a),np.cos(a),
                        self.phase<19,self.phase>=24)

    def rule(self):
        return np.where(self.energy<1,0,np.where((self.phase>=24)&(self.buffer>0),2,1))

    def step(self,a):
        self.energy = np.minimum(12,self.energy+1.*(self.phase<19))
        snap = (a==1)&(self.energy>=1)&(self.buffer<10)
        radio = (a==2)&(self.phase>=24)&(self.energy>=1)&(self.buffer>0)
        self.mode = snap.astype(int)+2*radio
        self.energy -= snap|radio
        self.buffer += snap.astype(float)-radio
        self.sent += radio
        self.phase = (self.phase+1)%32
        return radio*1.+.06*snap-.12*((a!=0)&~(snap|radio))-.08*(self.energy<1)
