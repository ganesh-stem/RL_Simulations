"""Generate an offline video index and the per-project experiment notes."""
from pathlib import Path
import importlib
import json
import numpy as np
from lab import PROJECTS, ROOT, N, T

cards = []
rows = []
for i,name in enumerate(PROJECTS,1):
    env = importlib.import_module(name+'.env')
    folder = ROOT/name
    data = json.loads((folder/'results.json').read_text())
    seed = data['test_seed']
    epochs = data['train_steps']//(N*T)
    labels = ['PPO','A2C','DQN','Rule']
    values = {k:np.asarray(data[k]) for k in labels}
    means = {k:v.mean() for k,v in values.items()}
    first,second = sorted(labels,key=means.get,reverse=True)[:2]
    delta = values[first]-values[second]
    wins = int((delta>1e-6).sum())
    losses = int((delta< -1e-6).sum())
    rng = np.random.default_rng(89)
    lower,upper = np.quantile(rng.choice(delta,(5000,len(delta))).mean(axis=1),[.025,.975])
    numbers = ' | '.join(f'{v:.3f}' for v in means.values())
    table = chr(10).join(f'| {k} | {means[k]:.3f} | {data["training"][k]["chosen_epoch"] if k!="Rule" else "Fixed"} |' for k in labels)
    cardscores = ' &nbsp; '.join(f'{k} <b>{means[k]:.3f}</b>' for k in labels)
    print(name,first,second,round(lower,3),round(upper,3))
    rows.append(f'| [{env.TITLE}]({name}/README.md) | {numbers} | [Video]({name}/simulation.mp4) |')
    (folder/'README.md').write_text(f"""# {env.TITLE}

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

{env.INFO}

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
{table}

{first} scored higher than {second} in {wins} trials, lower in {losses} and tied in {256-wins-losses}. Their mean difference was {delta.mean():.3f} points. A descriptive 95% paired bootstrap interval for that difference is [{lower:.3f}, {upper:.3f}]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py {name} --epochs {epochs}
    python render.py {name}

Each agent trained for {epochs} epochs with {data['train_steps']:,} transitions. The test batch used seed {seed}. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
""")
    cards.append(f"""<article><video controls muted playsinline preload="none" poster="{name}/preview.png" src="{name}/simulation.mp4"></video>
<section><small>EXPERIMENT {i:02}</small><h2>{env.TITLE}</h2><p>{env.TASK}</p>
<div>{cardscores}</div>
<details><summary>How it works</summary><p>{env.INFO}</p><a href="{name}/env.py">Environment</a> &nbsp; <a href="{name}/results.json">Test scores</a></details></section></article>""")

(ROOT/'index.html').write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Control Lab</title>
<style>
body{margin:auto;max-width:1240px;padding:5vw;background:#061322;color:#eff6ff;font:17px system-ui}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:28px}
article{border-radius:18px;overflow:hidden;background:#10283c}section{padding:22px}
video{width:100%;display:block}h1{font-size:clamp(38px,6vw,74px);letter-spacing:-.055em;margin:10px 0}
h2{margin:6px 0}p{color:#bbcede;line-height:1.5;margin:6px 0 18px}
small,b,a{color:#55edcc}small{letter-spacing:2px}strong{color:#ffd272}
summary{cursor:pointer;margin:18px 0 8px;color:#a9c6dd}header{margin-bottom:42px}
</style><header><small>FOSVIRTA &nbsp; REINFORCEMENT LEARNING</small>
<h1>Control Lab</h1><p>PPO, A2C, DQN and a rule-based controller compete in ten simulations. Each video follows one trial, then compares mean scores across 256 matched trials.<br>Higher scores are better within each experiment.</p></header><main>"""+''.join(cards)+"""</main>
<script>document.querySelectorAll('video').forEach(v=>v.onplay=()=>document.querySelectorAll('video').forEach(w=>{if(w!==v)w.pause()}))</script></html>""")

(ROOT/'README.md').write_text("""# Control Lab

Open index.html locally to browse ten silent simulations. Each project includes a NumPy environment, a state feedback or scheduling rule, trained Fosvirta PPO, A2C and DQN checkpoints, per-trial test scores, a saved trajectory, an illustration and an MP4. All projects use the shared training and rendering code in this directory.

![Ten projects](gallery.png)

## Mean episode score

| Project | PPO | A2C | DQN | Rule | Replay |
|---|---:|---:|---:|---:|---|
"""+'\n'.join(rows)+"""

Higher scores are better within a row. Negative scores reflect costs. Scores have different units and rewards across tasks. A higher score does not necessarily mean a higher task completion rate.

## Protocol

Each project compares three Fosvirta algorithms with one hand-written rule. PPO uses a clipped policy update. A2C uses an actor and critic with shorter rollouts. DQN learns action values from replayed experience. Every method sees the same external random events for each test case.

The three agents share a training budget of 32 epochs each (48 for Retro Burn), 128 parallel 128-step episodes per epoch, two hidden layers of 48 units, seed 11 and a discount factor of 0.98. Rewards are scaled during training only. The models get equal interactions, not equal amounts of computation. The PPO checkpoints were reused from the initial experiments. Every four epochs, mean reward on validation seed 6001 selects the best checkpoint so far. Training batch seeds start at 100. All four controllers are tested without exploration on 256 new scenarios using seed 781234.

The replay shows the first trial. The small plots track cumulative score using shared axes. Individual project notes compare the top two sample means with 5,000 paired bootstrap resamples of test scenarios. The intervals are descriptive, with no correction for choosing the top pair after testing.

These are small educational models with one training seed and simple baselines. Close differences can be noise. They are unsuitable for operational decisions. The physics and time scales are simplified. Video playback uses eight decisions per second.

## Running locally

From this directory use Python with NumPy and [Fosvirta](https://pypi.org/project/fosvirta/) for training and verification. Tested in Linux under WSL. Use Pillow, NumPy, FFmpeg on PATH and Arial or DejaVu Sans to render locally. Training overwrites checkpoints and scores. Rendering uses saved states without requiring Fosvirta.

    python lab.py ridge_runner balance_beam ice_guard reef_survey sun_store floodgate sky_lift orbit_link fire_watch
    python lab.py retro_burn --epochs 48
    python verify.py
    python render.py
    python catalog.py

Use the commands inside a project README to train and render just that project. Keep the other project folders alongside it for gallery generation. The verifier reloads all 30 policies and checks all 10,240 scores and the first trial for each controller.
""")
