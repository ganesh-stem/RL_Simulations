"""Lunar Rally. Distances in metres, angles in radians."""
import json
from pathlib import Path

import fosvirta as fv
import numpy as np

ROOT = Path(__file__).parent
DT = .1
RADIUS = 1.2
START = [4., 12., -1.2]
COURSE = [[7,5],[16,3],[21,9],[29,5],[37,4],[40,12],
          [34,17],[27,13],[22,21],[12,20],[13,13],[4,12]] * 2


def observation(x, goal):
    dx, dy = (goal - x[..., :2]).T
    angle = np.arctan2(dy, dx) - x[..., 2]
    return np.stack([np.cos(angle), np.sin(angle), np.hypot(dx, dy)/12], axis=-1).astype('f')


def move(x, u):
    x[..., 2] += u[..., 1] * DT
    x[..., 0] += u[..., 0] * DT * np.cos(x[..., 2])
    x[..., 1] += u[..., 0] * DT * np.sin(x[..., 2])


def train():
    n = 128
    rng = np.random.default_rng(10)
    agent = fv.rl.Agent('ppo', 3, fv.rl.Box([0.,-2.4],[5.,2.4]), n_envs=n,
                        hidden=[48,48], n_steps=64, minibatch_size=512, epochs=4, lr=.001, seed=42)
    x = np.zeros((n,3))
    goal = rng.uniform(-10,10,(n,2))
    for _ in range(4096):
        dist = np.linalg.norm(goal-x[:,:2],axis=1)
        u = agent.act(observation(x,goal))
        move(x,u)
        new = np.linalg.norm(goal-x[:,:2],axis=1)
        hit = new <= RADIUS
        reward = (dist-new)*2 + hit*3 - .03
        agent.observe(reward.astype('f'),observation(x,goal),hit,np.zeros(n,bool))
        x[hit] = 0
        goal[hit] = rng.uniform(-10,10,(hit.sum(),2))
    path = str(ROOT/'ppo.fvrl')
    agent.save(path)
    return fv.rl.load(path)



PITS = np.array([[11,4.3],[18,6],[25,7],[39,8],[31,15],[24,17],[13,16],[5,8]])
PIT_RADIUS = 1.15
H = 18


def proposal(pilot, x, goal):
    state = x.copy()
    actions = np.zeros((1,1,H,2))
    for a in actions[0,0]:
        a[:] = pilot.act(observation(state,goal)[None],explore=False).reshape(2)
        move(state,a)
    return actions


def run(name, pilot, seed):
    opts = dict(horizon=H, dt=DT, u_min=[0,-2.4], u_max=[5,2.4], u_init=[4,0])
    if name != 'PPO':
        if name == 'CEM':
            opts.update(weighting='cem',iterations=3,adapt_sigma=True)
        plan = fv.control.MPPI('unicycle', **opts, samples=32 if name=='CEM' else 96,
                               sigma=[1.4,1.7], seed=seed,temperature=.65,noise_memory=.45)
        plan.set_costs(goal=1,goal_terminal=5,control=.005,obstacle=80,
                       radius=0.,obstacle_margin=.35,collision=100)
        plan.set_obstacles([[a,b,0,0,PIT_RADIUS] for a,b in PITS])
    x = np.array(START)
    history = [[*START,0,0]]
    i = exposure = 0
    changes, forecasts = [], []
    for tick in range(800):
        goal = np.array(COURSE[i],float)
        if name == 'PPO':
            u = pilot.act(observation(x,goal)[None],explore=False)
        else:
            plan.set_goals(goal)
            candidate = proposal(pilot,x,goal) if name=='PPO + MPPI' else None
            u = plan.act(x,candidates=candidate)
            if candidate is not None:
                ghost = x.copy()
                forecast = []
                for a in candidate[0,0]:
                    move(ghost,a)
                    forecast.append(ghost[:2].tolist())
                forecasts.append(forecast)
                changes.append(float(np.linalg.norm(u-candidate[0,0,0])))
        u = np.asarray(u).reshape(2)
        assert np.all(u >= [-.0001,-2.401]) and np.all(u <= [5.001,2.401])
        move(x,u)
        exposure += int(np.min(np.linalg.norm(PITS-x[:2],axis=1)) <= PIT_RADIUS)
        if np.linalg.norm(x[:2]-goal) <= RADIUS:
            i += 1
        history.append([*x,i,exposure])
        if i == len(COURSE):
            break
    print(seed,name,i,tick+1,exposure,flush=True)
    return dict(path=history,changes=changes,forecasts=forecasts)


if __name__ == '__main__':
    import sys
    pilot = train() if '--train' in sys.argv else fv.rl.load(str(ROOT/'ppo.fvrl'))
    results = []
    for seed in range(19,24):
        runs = {k:run(k,pilot,seed) for k in ['PPO','MPPI','CEM','PPO + MPPI']}
        results.append({k:v['path'][-1][3:] + [len(v['path'])-1] for k,v in runs.items()})
        if seed == 19:
            (ROOT/'runs.json').write_text(json.dumps(dict(course=COURSE, dt=DT, radius=RADIUS,
                pits=PITS.tolist(),pit_radius=PIT_RADIUS,runs=runs)))
    (ROOT/'results.json').write_text(json.dumps(results,indent=2))

