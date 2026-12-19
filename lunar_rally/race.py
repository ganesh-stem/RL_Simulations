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


PIT_RADIUS = 1.15
H = 18
NAMES = ['PPO','MPPI','CEM','PPO + MPPI']


def observation(x, goal, pits):
    dx, dy = (goal - x[..., :2]).T
    bearing = np.arctan2(dy, dx)
    angle = bearing - x[..., 2]
    offsets = pits - x[..., None, :2]
    dist = np.linalg.norm(offsets, axis=-1)
    forward = offsets[...,0]*np.cos(bearing)[...,None]+offsets[...,1]*np.sin(bearing)[...,None]
    side = offsets[...,1]*np.cos(bearing)[...,None]-offsets[...,0]*np.sin(bearing)[...,None]
    # Prioritize nearby craters that obstruct the line to the checkpoint.
    index = np.argmin(dist + abs(side) + 4*(forward < -.3), axis=-1)[...,None]
    def pick(a):
        return np.take_along_axis(a,index,axis=-1)[...,0]
    proximity = np.clip(1-pick(dist)/6,0,1)
    return np.stack([np.cos(angle),np.sin(angle),np.hypot(dx,dy)/12,
                     proximity,proximity*np.clip(pick(side),-2,2),
                     proximity*pick(forward)],axis=-1).astype('f')


def move(x, u):
    x[..., 2] += u[..., 1] * DT
    x[..., 0] += u[..., 0] * DT * np.cos(x[..., 2])
    x[..., 1] += u[..., 0] * DT * np.sin(x[..., 2])


def train():
    n = 128
    rng = np.random.default_rng(10)
    agent = fv.rl.Agent('ppo',6,fv.rl.Box([0.,-2.4],[5.,2.4]),n_envs=n,
                        hidden=[64,64],n_steps=64,minibatch_size=512,epochs=4,lr=.0005,seed=42)
    x = np.zeros((n,3))
    goals = np.zeros((n,2))
    pits = np.zeros((n,1,2))
    age = np.zeros(n,int)

    def reset(mask):
        m = mask.sum()
        age[mask] = 0
        x[mask] = 0
        x[mask,2] = rng.uniform(-np.pi,np.pi,m)
        goals[mask,0] = rng.uniform(6,13,m)
        pits[mask,0,0] = rng.uniform(2,goals[mask,0]-2)
        pits[mask,0,1] = rng.uniform(-2.5,2.5,m)
        pits[mask,0,1] += 10*(rng.random(m)<.2)

    reset(np.ones(n,bool))
    log = []
    wins = contacts = timeouts = 0
    for step in range(1,16385):
        dist = np.linalg.norm(goals-x[:,:2],axis=1)
        u = agent.act(observation(x,goals,pits))
        move(x,u)
        age += 1
        new = np.linalg.norm(goals-x[:,:2],axis=1)
        clearance = np.linalg.norm(pits[:,0]-x[:,:2],axis=1)-PIT_RADIUS
        hit = new <= RADIUS
        crash = clearance <= 0
        reward = (dist-new)*2 + hit*5 - .06 - 14*crash - 2*np.maximum(.5-clearance,0)
        terminal = hit | crash
        timeout = (age>=80) & ~terminal
        agent.observe(reward.astype('f'),observation(x,goals,pits),terminal,timeout)
        reset(terminal | timeout)
        wins += int(hit.sum())
        contacts += int(crash.sum())
        timeouts += int(timeout.sum())
        if step%1024 == 0:
            log.append(dict(transitions=step*n,arrivals=wins,contacts=contacts,
                            timeouts=timeouts))
            print(step,wins,contacts,flush=True)
            wins = contacts = timeouts = 0
    (ROOT/'training.json').write_text(json.dumps(log,indent=2))
    agent.save(str(ROOT/'ppo.fvrl'))


def layout(seed):
    rng = np.random.default_rng(seed)
    points = np.array(COURSE[:12],float)
    points[:-1] += rng.uniform(-.85,.85,(11,2))
    pits = []
    for j in sorted(rng.choice(12,8,replace=False)):
        a,b = points[j-1],points[j]
        normal = (b-a)[::-1]*[-1,1]/np.linalg.norm(b-a)
        pits.append(a+(b-a)*rng.uniform(.42,.58)+normal*rng.uniform(-.85,.85))
    return points.tolist()*2,np.array(pits)


def proposal(pilot, x, goal, pits):
    state = x.copy()
    actions = np.zeros((1,1,H,2))
    for a in actions[0,0]:
        a[:] = pilot.act(observation(state,goal,pits)[None],explore=False).reshape(2)
        move(state,a)
    return actions


def run(name, pilot, seed, course, pits):
    opts = dict(horizon=H, dt=DT, u_min=[0,-2.4], u_max=[5,2.4], u_init=[4,0])
    if name != 'PPO':
        if name == 'CEM':
            opts.update(weighting='cem',iterations=3,adapt_sigma=True)
        plan = fv.control.MPPI('unicycle', **opts, samples=32 if name=='CEM' else 96,
                               sigma=[1.4,1.7], seed=seed,temperature=.65,noise_memory=.45)
        plan.set_costs(goal=1,goal_terminal=5,control=.005,obstacle=80,
                       radius=0.,obstacle_margin=.35,collision=100)
        plan.set_obstacles([[a,b,0,0,PIT_RADIUS] for a,b in pits])
    x = np.array(START)
    history = [[*START,0,0]]
    i = exposure = 0
    changes, forecasts = [], []
    for tick in range(800):
        goal = np.array(course[i],float)
        if name == 'PPO':
            u = pilot.act(observation(x,goal,pits)[None],explore=False)
        else:
            plan.set_goals(goal)
            candidate = proposal(pilot,x,goal,pits) if name=='PPO + MPPI' else None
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
        exposure += int(np.min(np.linalg.norm(pits-x[:2],axis=1)) <= PIT_RADIUS)
        if np.linalg.norm(x[:2]-goal) <= RADIUS:
            i += 1
        history.append([*x,i,exposure])
        if i == len(course):
            break
    print(seed,name,i,tick+1,exposure,flush=True)
    positions = np.asarray(history)[:,:2]
    step = np.diff(positions,axis=0)
    delta = pits-positions[:-1,None,:]
    along = (delta*step[:,None,:]).sum(axis=2)/np.maximum((step**2).sum(axis=1)[:,None],1e-15)
    closest = delta-np.clip(along,0,1)[:,:,None]*step[:,None,:]
    clearance = float(np.linalg.norm(closest,axis=2).min()-PIT_RADIUS)
    return dict(path=history,changes=changes,forecasts=forecasts,clearance=clearance)


if __name__ == '__main__':
    import sys
    if '--train' in sys.argv:
        train()
    pilot = fv.rl.load(str(ROOT/'ppo.fvrl'))
    validation = '--validate' in sys.argv
    results = []
    for seed in (range(100,103) if validation else range(2000,2020)):
        course,pits = layout(seed)
        runs = {k:run(k,pilot,seed,course,pits) for k in NAMES}
        results.append(dict(seed=seed,course=course,pits=pits.tolist(),scores={
            k:dict(checkpoints=v['path'][-1][3],exposed_ticks=v['path'][-1][4],
                   ticks=len(v['path'])-1,min_clearance=v['clearance']) for k,v in runs.items()}))
        if seed == 2000:
            (ROOT/'runs.json').write_text(json.dumps(dict(seed=seed,course=course,dt=DT,radius=RADIUS,
                pits=pits.tolist(),pit_radius=PIT_RADIUS,runs=runs)))
    if not validation:
        (ROOT/'results.json').write_text(json.dumps(results,indent=2))
