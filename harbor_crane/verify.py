"""Check replay actions, paired conditions, hold rule and reported scores."""
import json
from pathlib import Path

import numpy as np

from crane import Crane, LIMIT, HOLD

ROOT = Path(__file__).parent
runs = json.loads((ROOT/'replay.json').read_text())
results = json.loads((ROOT/'results.json').read_text())['results']
for name, logs in runs.items():
    result = results[name]
    assert len(result['ticks']) == len(result['peak_deg']) == 256
    assert all(HOLD <= t <= LIMIT+1 for t in result['ticks'])
    e = Crane(256,9146)
    for t in range(max(map(len,logs))):
        u = np.zeros(256)
        for j,log in enumerate(logs):
            if t >= len(log):
                continue
            row = log[t]
            np.testing.assert_allclose(row[:8],[e.x[j],e.v[j],e.theta[j],e.omega[j],
                e.length[j],e.goal[j],e.wind()[j],e.streak[j]],atol=1e-6)
            u[j] = row[8]
            assert abs(u[j])<=1
            if t == len(log)-1:
                assert t==LIMIT or row[7]==HOLD
                assert result['ticks'][j] == (t if row[7]==HOLD else LIMIT+1)
                peak = np.degrees(max(abs(a[2]) for a in log[1:]))
                np.testing.assert_allclose(result['peak_deg'][j],peak)
            else:
                assert row[7]<HOLD
        e.step(u)
    print(name,'verified')
