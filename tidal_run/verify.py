"""Check paired starts and reconstruct the simulated sea against the wheel."""
import json
from pathlib import Path
import numpy as np
from experiment import ocean, STEPS

root = Path(__file__).parent
runs = json.loads((root/'replay.json').read_text())
results = json.loads((root/'results.json').read_text())
env = ocean(256)
obs = env.reset(np.arange(256)+50000)
assert not np.any(obs[:,10:12]) and np.any(env.currents)
for i in range(3):
    sea = env.sea(i)
    wave = {k:np.array(v) for k,v in runs['PPO'][i]['components'].items()}
    p = np.array([[0.,0.],[3.,-1.],[10.,-6.]])
    for t in [0.,1.5,8.]:
        phase = wave['wavenumber']*(p[:,0,None]*wave['direction_x']+p[:,1,None]*wave['direction_y'])
        height = np.cos(phase + wave['phase'] - t*wave['omega']) @ wave['amplitude']
        np.testing.assert_allclose(height,sea.elevation(p,t),atol=1e-6)
    for name,records in runs.items():
        r = records[i]
        np.testing.assert_allclose(r['goal'],env.goals[i])
        np.testing.assert_allclose(r['current'],env.currents[i])
        np.testing.assert_allclose(r['path'][0],env.poses[i])
        dist = np.linalg.norm(np.array(r['path'])[:,:2]-env.goals[i],axis=1)
        assert np.all(dist[:-1]>2) and (dist[-1]<=2)==(r['outcome']==1)
        assert len(r['path'])-1 == results[name]['ticks'][i]
for name,r in results.items():
    assert len(r['ticks'])==len(r['outcome'])==256 and max(r['ticks'])<=STEPS
    print(name, r['outcome'].count(1),np.mean(r['ticks'])*.2)
