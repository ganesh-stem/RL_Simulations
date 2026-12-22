"""Shared runner for the ten discrete-control experiments."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECTS = ['retro_burn','ridge_runner','balance_beam','ice_guard','reef_survey',
            'sun_store','floodgate','sky_lift','orbit_link','fire_watch']
T = 128
N = 128


class World:
    def __init__(self,n,seed):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.total = np.zeros(n)
        self.init()

    def zeros(self):
        return np.zeros(self.n)

    def obs(self,*features):
        return np.column_stack(features).astype('f')

    def advance(self,a):
        reward = self.step(a)
        self.t += 1
        self.total += reward
        return reward.astype('f')

    def snapshot(self):
        return {k:v[0].tolist() for k,v in vars(self).items()
                if isinstance(v,np.ndarray) and v.ndim and len(v)==self.n}


def trial(mod,pilot,seed,n,record=False):
    e = mod.Env(n,seed)
    frames = []
    if record:
        frames.append(e.snapshot())
    for _ in range(T):
        a = e.rule() if pilot is None else pilot.act(e.inputs(),explore=False)
        a = np.asarray(a).reshape(n).astype(int)
        assert np.all((a>=0)&(a<mod.ACTIONS))
        e.advance(a)
        if record:
            frames.append(e.snapshot())
    assert np.isfinite(e.total).all()
    return e.total,frames


FILES = {'PPO':'pilot.fvrl','A2C':'a2c.fvrl','DQN':'dqn.fvrl'}
TEST_SEED = 781234


def fit(m,path,label,epochs):
    import fosvirta as fv
    size = m.Env(N,0).inputs().shape[1]
    if label == 'DQN':
        opts = dict(train_every=64,learning_starts=4096,batch_size=128,buffer_size=80000)
    else:
        opts = dict(n_steps=64 if label=='PPO' else 16,minibatch_size=512,epochs=4)
    model = fv.rl.Agent(label.lower(),size,fv.rl.Discrete(m.ACTIONS),n_envs=N,
                        hidden=[48,48],lr=.001,gamma=.98,seed=11,**opts)
    best = -np.inf
    curve = []
    for epoch in range(epochs):
        e = m.Env(N,100+epoch)
        for t in range(T):
            a = model.act(e.inputs())
            r = e.advance(np.asarray(a).reshape(N).astype(int))
            model.observe(r*m.SCALE,e.inputs(),np.full(N,t==T-1),np.zeros(N,bool))
        if (epoch+1)%4==0 or epoch==epochs-1:
            val = float(trial(m,model,6001,N)[0].mean())
            curve.append([epoch+1,val])
            if val>best:
                best,selected = val,epoch+1
                model.save(str(path/FILES[label]))
    return dict(validation=curve,chosen_epoch=selected)


def train(name,epochs,reuse):
    import fosvirta as fv
    path = ROOT/name
    m = importlib.import_module(name+'.env')
    data = dict(train_steps=epochs*N*T,test_seed=TEST_SEED,training={})
    for label in FILES:
        if label=='PPO' and reuse:
            old = json.loads((path/'results.json').read_text())
            assert old['train_steps']==data['train_steps']
            stats = old['training']['PPO'] if 'training' in old else {
                key:old[key] for key in ('validation','chosen_epoch')}
        else:
            stats = fit(m,path,label,epochs)
        data['training'][label] = stats
    replay = {}
    for label in [*FILES,'Rule']:
        agent = None if label=='Rule' else fv.rl.load(str(path/FILES[label]))
        scores,frames = trial(m,agent,TEST_SEED,256,True)
        data[label] = scores.tolist()
        replay[label] = frames
    (path/'results.json').write_text(json.dumps(data,indent=2))
    (path/'replay.json').write_text(json.dumps(replay,allow_nan=False))
    print(name,*(round(np.mean(data[k]),3) for k in replay),flush=True)


if __name__=='__main__':
    sys.modules['lab'] = sys.modules[__name__]
    parser = argparse.ArgumentParser()
    parser.add_argument('projects',nargs='*')
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--reuse-ppo',action='store_true')
    args = parser.parse_args()
    for project in args.projects or PROJECTS:
        train(project,args.epochs or (48 if project=='retro_burn' else 32),args.reuse_ppo)
