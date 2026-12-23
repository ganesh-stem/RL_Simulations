"""Four pilots on identical missions, using the Control Lab PPO, A2C and DQN recipes."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'control_lab'))
from lab import World, FILES, fit, T

MISSIONS = ['mars','europa','orbital','nightfall','slingshot']
N = 256
SEED = 847612


def test(m,policy,storm=False,exact=False):
    e = m.Env(N,SEED+int(storm))
    if storm:
        e.gusts *= 2.5
        e.width = .55

    histories = [[{k:v[i].tolist() for k,v in vars(e).items() if not k.startswith('_') and isinstance(v,np.ndarray)}]
                 for i in range(3)]
    for _ in range(T):
        a = e.exact() if exact else (e.rule() if policy is None else policy.act(e.inputs(),explore=False))
        a = np.asarray(a).reshape(N).astype(int)
        assert np.all((a>=0)&(a<m.ACTIONS))
        e.advance(a)
        for i,h in enumerate(histories):
            h.append({k:v[i].tolist() for k,v in vars(e).items() if not k.startswith('_') and isinstance(v,np.ndarray)})
    return {k:v.tolist() for k,v in e.metrics().items()},histories


def run(name,verify,evaluate):
    import fosvirta as fv
    m = importlib.import_module(name+'.env')
    path = ROOT/name
    scores,frames = {},{}
    if verify:
        old = json.loads((path/'results.json').read_text())
        replay = json.loads((path/'replay.json').read_text())
    pilots = [*FILES,m.RULE]
    if name=="slingshot":
        pilots.append("Flight computer")
    for k in pilots:
        model = None
        if k in FILES:
            if not verify and not evaluate:
                stats = fit(m,path,k,40)
                (path/(k.lower()+'_curve.json')).write_text(json.dumps(stats))
            model = fv.rl.load(str(path/FILES[k]))
        scores[k],frames[k] = test(m,model,exact=k=="Flight computer")
        if name=='mars':
            extra,weather = test(m,model,True)
            scores[k].update({'storm_'+f:v for f,v in extra.items()})
            frames[k] = frames[k][:1]+weather[:2]
        print(name,k,{key:round(np.mean(value),3) for key,value in scores[k].items()},flush=True)
        if verify:
            assert scores[k]==old[k] and frames[k]==replay[k]
    if not verify:
        (path/'results.json').write_text(json.dumps(scores,allow_nan=False))
        (path/'replay.json').write_text(json.dumps(frames,allow_nan=False))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('missions',nargs='*')
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--evaluate',action='store_true')
    args = ap.parse_args()
    for name in args.missions or [m for m in MISSIONS if (ROOT/m/"env.py").is_file()]:
        run(name,args.verify,args.evaluate)

