"""Load the thirty checkpoints and reproduce all held-out scores and replay frames."""
import importlib
import json
import numpy as np
import fosvirta as fv
from lab import PROJECTS,ROOT,trial,FILES


for project in PROJECTS:
    path = ROOT/project
    m = importlib.import_module(project+'.env')
    data = json.loads((path/'results.json').read_text())
    replay = json.loads((path/'replay.json').read_text())
    seed = data['test_seed']
    for label in [*FILES,'Rule']:
        agent = None if label=='Rule' else fv.rl.load(str(path/FILES[label]))
        scores,frames = trial(m,agent,seed,256,True)
        np.testing.assert_allclose(scores,data[label],atol=1e-6)
        assert frames == replay[label]
    print(project,'verified',flush=True)
