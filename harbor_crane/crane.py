"""Horizontal trolley and pendulum with a fixed cable per lift. SI units."""
import numpy as np

DT = .1
LIMIT = 220
HOLD = 10
TOL = .35
SPEED = .25


class Crane:
    def __init__(self, n, seed):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.x, self.v, self.theta, self.omega, self.length, self.goal, self.gust, self.phase = np.zeros((8,n))
        self.time, self.streak = np.zeros((2,n),int)
        self.reset(np.ones(n,bool))

    def reset(self, mask):
        m = mask.sum()
        r = self.rng
        self.x[mask] = r.uniform(0,2,m)
        self.goal[mask] = r.uniform(12,18,m)
        self.length[mask] = r.uniform(3,7,m)
        self.theta[mask] = r.uniform(-.12,.12,m)
        self.v[mask] = self.omega[mask] = 0
        self.time[mask] = self.streak[mask] = 0
        self.gust[mask] = r.uniform(.1,.75,m)
        self.phase[mask] = r.uniform(0,6.28,m)
        return self.obs()

    def wind(self):
        t = self.time*DT
        return self.gust*(np.sin(1.7*t+self.phase)+.45*np.sin(3.1*t-self.phase))

    def load(self):
        return self.x+self.length*np.sin(self.theta), self.v+self.length*self.omega*np.cos(self.theta)

    def obs(self):
        return np.stack(((self.goal-self.x)/10,self.v/3,self.theta*3,self.omega*2,
                         (self.length-5)/2,self.wind(),self.streak/HOLD),axis=1).astype('f')

    def step(self, action):
        old = abs(self.goal-self.x)
        wind = self.wind()
        a = np.asarray(action).reshape(self.n).clip(-1,1)*2.5
        # Semi-implicit integration with four substeps per control interval.
        h = DT/4
        for _ in range(4):
            dv = np.clip(self.v+h*a,-3,3)-self.v
            self.omega += h*((-9.81*np.sin(self.theta)+(wind-dv/h)*np.cos(self.theta))/self.length-.14*self.omega)
            self.theta += h*self.omega
            self.v += dv
            self.x += h*self.v
        self.time += 1
        pos, speed = self.load()
        error = abs(pos-self.goal)
        aligned = (error<=TOL) & (abs(speed)<=SPEED) & (abs(self.v)<=SPEED) & (abs(self.theta)<=.06)
        self.streak[:] = np.where(aligned,self.streak+1,0)
        done = self.streak>=HOLD
        timeout = (self.time>=LIMIT) & ~done
        reward = (2*(old-abs(self.goal-self.x))-.08-.12*np.minimum(error,3)
                  -.35*abs(self.theta)-.15*abs(self.omega)+aligned*.9+done*8
                  -.18*(abs(self.goal-self.x)<1)*abs(self.v))
        return self.obs(),reward.astype('f'),done,timeout
