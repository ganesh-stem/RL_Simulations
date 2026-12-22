"""Pilot a twin-thruster boat with the current sensor disabled."""
import json
from pathlib import Path

import fosvirta as fv
import numpy as np

ROOT = Path(__file__).parent
N, LENGTH, STEPS = 48, 32, 128
DT = .2


def ocean(n):
    return fv.rl.BoatInWaves(n_envs=n, dt=DT, max_steps=STEPS, observe_current=False,
        current_max=.85, wind_min=5, wind_max=14, goal_distance_min=20,
        goal_distance_max=36, threads=3)


def memory(model,n):
    return np.zeros((2,n,model.state_size),np.float32)


def test(model,kind,seed,n,record=False):
    env = ocean(n)
    obs = env.reset(np.arange(n)+seed)
    if kind in ('Recurrent PPO','Memory reset'):
        h,c = memory(model,n)
    paths = [env.poses.copy()]
    arrivals = np.full(n,STEPS)
    active = np.ones(n,bool)
    for t in range(STEPS):
        assert not obs[:,10:12].any()
        if kind=='Bearing':
            turn = np.clip(2.5*obs[:,3],-1,1)
            fwd = .9*(obs[:,4]>.2)
            a = np.column_stack((fwd-turn,fwd+turn))
        elif kind=='PPO':
            a = model.act(obs,explore=False)
        else:
            if kind=='Memory reset':
                h.fill(0)
                c.fill(0)
            a,_ = model.act(obs,h,c,explore=False)
        obs,_,te,tr = env.step(np.clip(a,-1,1).astype('f'))
        arrivals[active & (env.outcomes==1)] = t+1
        active &= ~(te|tr)
        paths.append(env.poses.copy())
    score = dict(ticks=arrivals.tolist(),outcome=env.outcomes.tolist())
    print(kind,seed,int((env.outcomes==1).sum()),round(arrivals.mean()*DT,3),flush=True)
    records = []
    if record:
        for i in range(3):
            sea = env.sea(i)
            records.append(dict(goal=env.goals[i].tolist(),weather=env.weather[i].tolist(),
                current=env.currents[i].tolist(),components={k:v.tolist() for k,v in sea.components.items()},
                path=np.asarray(paths)[:arrivals[i]+1,i].tolist(),outcome=int(env.outcomes[i])))
    return score,records


def train():
    e = ocean(N)
    m = fv.rl.RecurrentPpo(16,action_dim=2,lstm_units=32,seq_len=LENGTH,lr=.0015,
        epochs=4,minibatch_sequences=12,ent_coef=.003,seed=17)
    p = fv.rl.Agent('ppo',16,e.action_space,n_envs=N,hidden=[48,48],n_steps=64,
                    minibatch_size=384,epochs=4,lr=.0006,seed=17)
    curve = []
    for epoch in range(80):
        seeds = 1000+epoch*N+np.arange(N)
        for rec in (False,True):
            obs = e.reset(seeds)
            h,c = memory(m,N)
            for block in range(STEPS//LENGTH):
                h0,c0 = h.copy(),c.copy()
                buffer = []
                for _ in range(LENGTH):
                    if rec:
                        a,lp = m.act(obs,h,c)
                    else:
                        a = p.act(obs)
                    nxt,r,te,tr = e.step(np.clip(a,-1,1).astype('f'))
                    # A fixed-length trial has an absorbing terminal state.
                    end = e.outcomes!=0
                    if rec:
                        buffer.append((obs,a,lp,r*.1,end))
                        h[end],c[end] = 0,0
                    else:
                        p.observe(r*.1,nxt,end,np.zeros(N,bool))
                    obs = nxt
                if rec:
                    boot = m.value(obs,h,c)
                    o,u,lp,reward,term = [np.stack(col,axis=1) for col in zip(*buffer)]
                    for j in range(N):
                        m.add_sequence(o[j],u[j],lp[j],reward[j],term[j].astype('f'),
                                       np.zeros(LENGTH,'f'),h0[j],c0[j],float(boot[j]))
                    m.learn()
        if (epoch+1)%10==0:
            print(epoch+1,flush=True)
            curve.append({kind:test(model,kind,9000,64)[0] for kind,model in
                          [('PPO',p),('Recurrent PPO',m)]})
    p.save(str(ROOT/'ppo.fvrl'))
    (ROOT/'validation.json').write_text(json.dumps(curve))
    return p,m


if __name__=='__main__':
    p,m = train()
    results, replay = {},{}
    for name,agent in [('Bearing',None),('PPO',p),('Recurrent PPO',m),('Memory reset',m)]:
        results[name],replay[name] = test(agent,name,50000,256,True)
    (ROOT/'results.json').write_text(json.dumps(results))
    (ROOT/'replay.json').write_text(json.dumps(replay))
