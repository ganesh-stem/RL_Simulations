import json
from pathlib import Path

import fosvirta as fv
import numpy as np

from crane import Crane, DT, LIMIT

ROOT = Path(__file__).parent


def train(name):
    n = 128
    env = Crane(n, 42)
    agent = fv.rl.Agent(name,7,fv.rl.Box([-1.],[1.]),n_envs=n,hidden=[64,64],
                        n_steps=64 if name=='ppo' else 16,minibatch_size=512,
                        epochs=4,lr=.0003 if name=="ppo" else .0006,gamma=.99,seed=7)
    obs = env.obs()
    best = float("inf")
    stats = []
    wins = losses = 0
    for t in range(20480):
        obs,r,end,trunc = env.step(agent.act(obs))
        agent.observe(r,obs,end,trunc)
        wins += int(end.sum())
        losses += int(trunc.sum())
        if (end|trunc).any():
            obs = env.reset(end|trunc)
        if (t+1)%1024 == 0:
            stats.append(dict(transitions=(t+1)*n,success=wins,timeout=losses))
            validation = score(evaluate(agent,83,128)[0])
            stats[-1]['validation'] = validation
            if validation < best:
                best = validation
                agent.save(str(ROOT/(name+'.fvrl')))
            print(name,stats[-1],flush=True)
            wins = losses = 0
    (ROOT/(name+'_training.json')).write_text(json.dumps(stats,indent=2))


def evaluate(agent,seed,n,record=False):
    e = Crane(n,seed)
    times = np.full(n,LIMIT+1)
    peaks = np.zeros(n)
    episodes = [[] for _ in range(3)]
    for t in range(LIMIT):
        if isinstance(agent,tuple):
            kp,kd,ka,kw = agent
            u = (kp*(e.goal-e.x)-kd*e.v+ka*e.theta+kw*e.omega)/2.5
        else:
            u = agent.act(e.obs(),explore=False)
        active = times>LIMIT
        if record:
            for j,log in enumerate(episodes):
                if active[j]:
                    log.append([e.x[j],e.v[j],e.theta[j],e.omega[j],e.length[j],e.goal[j],
                                e.wind()[j],int(e.streak[j]),float(np.ravel(u)[j].clip(-1,1))])
        _,_,end,_ = e.step(u)
        peaks[active] = np.maximum(peaks[active],abs(e.theta[active]))
        times[end & active] = t+1
        if record:
            for j,log in enumerate(episodes):
                if active[j] and (end[j] or t==LIMIT-1):
                    log.append([e.x[j],e.v[j],e.theta[j],e.omega[j],e.length[j],e.goal[j],
                                e.wind()[j],int(e.streak[j]),0.])
    return dict(ticks=times.tolist(),peak_deg=np.degrees(peaks).tolist()),episodes


def score(result):
    return np.mean(np.minimum(result['ticks'],LIMIT))*DT


if __name__ == '__main__':
    import sys
    if '--train' in sys.argv:
        for name in ('ppo','a2c'):
            train(name)
    gains = [(p,d,k,w) for p in (.8,1.6,2.4) for d in (1.5,2.5,3.5)
             for k,w in [(0,0),(3,2),(5,4),(8,5)]]
    best = min(gains,key=lambda g:score(evaluate(g,83,128)[0]))
    print('gains',best,flush=True)
    result = {}
    replay = {}
    for name,agent in [('PPO',fv.rl.load(str(ROOT/'ppo.fvrl'))),
                       ('A2C',fv.rl.load(str(ROOT/'a2c.fvrl'))),('Feedback',best)]:
        data,logs = evaluate(agent,9146,256,True)
        print(name,score(data),sum(t<=LIMIT for t in data['ticks']),np.mean(data['peak_deg']),
              data['ticks'][:3],flush=True)
        result[name] = data
        replay[name] = logs
    (ROOT/'results.json').write_text(json.dumps(dict(gains=best,results=result),indent=2))
    (ROOT/'replay.json').write_text(json.dumps(replay))
