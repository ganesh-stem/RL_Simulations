"""Check replay geometry, timing and contact counts independently of Fosvirta."""
import json
from pathlib import Path

import numpy as np

data = json.loads(Path(__file__).with_name("runs.json").read_text())
pits = np.array(data["pits"])
goals = np.array(data["course"])
for name, run in data["runs"].items():
    p = np.array(run["path"])
    start = p[:-1,:2]
    step = np.diff(p[:,:2],axis=0)
    assert np.max(np.linalg.norm(step,axis=1)) <= .50001
    goal = goals[p[:-1,3].astype(int)]
    hit = np.linalg.norm(p[1:,:2]-goal,axis=1) <= data["radius"]
    assert np.array_equal(hit.cumsum(),p[1:,3]) and hit.sum()==24
    distances = np.linalg.norm(p[1:,None,:2]-pits,axis=2)
    exposed = distances.min(axis=1) <= data["pit_radius"]
    assert np.array_equal(exposed.cumsum(),p[1:,4])
    delta = pits-start[:,None,:]
    along = (delta*step[:,None,:]).sum(axis=2)/np.maximum((step**2).sum(axis=1)[:,None],1e-15)
    closest = delta-np.clip(along,0,1)[:,:,None]*step[:,None,:]
    clearance = np.linalg.norm(closest,axis=2).min()-data["pit_radius"]
    print(name, 'minimum segment clearance', round(clearance,4))
    if not exposed.any():
        assert clearance > 0
    if run["forecasts"]:
        assert np.shape(run["forecasts"]) == (len(step),18,2)
