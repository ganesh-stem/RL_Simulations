"""Write comparison.ipynb (cells without outputs). Run it with Jupyter to fill in the results:

    python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace comparison.ipynb
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text):
    return ("markdown", text)


def code(text):
    return ("code", text)


CELLS = [
    md("""# Robots in a maze: comparing reinforcement-learning algorithms

Sixteen robots stand in a maze they have never seen. Each has a **LiDAR** (16 distance sensors around it), knows the
direction and distance of its own goal, and must get there without touching a wall. Nobody tells the robots how:
they learn it by trial and error, with **reinforcement learning**.

This notebook compares five algorithms on exactly that task:

| Algorithm | Family | Actions |
|---|---|---|
| **DQN** | value-based: learns how good each move is | 5 moves (ahead, ahead-left, ahead-right, turn left, turn right) |
| **Rainbow** | DQN with six improvements combined | 5 moves |
| **PPO** | policy gradient: learns the probability of each move | 5 moves |
| **A2C** | a simpler, faster policy gradient | 5 moves |
| **SAC** | actor-critic for continuous control | steering and speed as continuous values |

The training was run with `run_comparison.py`; this notebook loads its results and models.

**Contents:** 1. the task · 2. results · 3. watching the robots · 4. training an agent yourself"""),
    code("""import json
import numpy as np
from IPython.display import Image, Markdown, display

import fosvirta as fv
from mazebots import animate, config, record
from mazebots.envs import make_env

results = json.load(open("results/results.json"))
print("algorithms:", ", ".join(results), " | seeds per algorithm:", len(next(iter(results.values()))))"""),
    md("""## 1. The task

Each robot sees 20 numbers: 16 LiDAR distances, the distance and bearing (as sine and cosine) of its goal, and the
time used. The reward follows the **shortest path**: moving closer to the goal along the maze's corridors earns
reward, each step costs a little, reaching the goal gives +10 and a crash −5 and ends the episode.

Training uses a new maze for every episode, and evaluation uses mazes never seen in training, so a good score means
the robots learned to *navigate*, not to memorize one maze. Here is the maze used for the animations below:"""),
    code("""algo = config.by_label("PPO")
env = make_env(algo, shared_map=True, map_seed=config.REPLAY_MAP_SEED)
env.reset(list(range(config.N_ENVS)))
cells = np.asarray(env.map(0).cells)
print(f"maze {cells.shape[1]} x {cells.shape[0]} cells, {np.mean(cells == 0):.0%} free;",
      f"{config.N_ENVS} robots, each with its own goal at least 8 cells away")
display(Image("media/comparison.png"))"""),
    md("""## 2. Results

### Learning curves

Each algorithm was trained with 3 seeds; every so often training paused and the agent was tested on 64 runs in
unseen mazes. The line is the mean over seeds and the band the range. The x-axis is **training time**, because the
algorithms differ about 80-fold in steps per second: a fair comparison gives each the same compute, not the same
number of steps."""),
    code("""display(Image("results/learning_curves.png"))"""),
    code("""rows = []
for label, runs in results.items():
    finals = [curve[-1] for curve in runs.values()]
    succ = np.array([f["success"] for f in finals]) * 100
    s2g = [f["steps_to_goal"] for f in finals if f["steps_to_goal"]]
    rows.append(f"| **{label}** | {succ.mean():.0f}% | {succ.min():.0f}–{succ.max():.0f}% | "
                f"{np.mean([f['crashed'] for f in finals]) * 100:.0f}% | {np.mean(s2g):.0f} | "
                f"{finals[0]['steps']:,} | {np.mean([f['seconds'] for f in finals]):.0f} s |")
display(Markdown("| algorithm | success | range over seeds | crashed | steps to goal | training steps | training time |\\n"
                 "|---|---|---|---|---|---|---|\\n" + "\\n".join(rows)))"""),
    code("""display(Image("results/final_scores.png"))"""),
    md("""## 3. Watching the robots

The best seed of each algorithm drives the same 16 robots from the same starts in the same unseen maze (8 are drawn).
Each robot has its own colour; its goal is the ring of the same colour, filled in when reached. The faint fan is
its LiDAR, the fading line its trail, and a red cross marks a crash."""),
    md("""![The same maze, the same robots, five algorithms](media/comparison.gif)"""),
    md("""Each algorithm on its own, larger:"""),
    md("""| DQN | Rainbow | PPO |
|---|---|---|
| ![DQN](media/dqn.gif) | ![Rainbow](media/rainbow.gif) | ![PPO](media/ppo.gif) |

| A2C | SAC |
|---|---|
| ![A2C](media/a2c.gif) | ![SAC](media/sac.gif) |"""),
    md("""## 4. Training an agent yourself

The full comparison takes about an hour (`python run_comparison.py`). Here is a short version: PPO for
600,000 steps, which takes well under a minute, then a replay in a fresh maze."""),
    code("""from mazebots.training import train

algo = config.by_label("PPO")
agent, curve = train(algo, seed=0, steps=600_000, checkpoints=3)
rec = record.run(agent, algo, config.N_ENVS, map_seed=777, reset_seed=0)
print("outcome in a new maze:", rec.outcome())
animate.save_gif([rec], "media/my_ppo.gif")
display(Markdown("![your PPO agent](media/my_ppo.gif)"))"""),
    md("""## What to take away

- With the same training time, **Rainbow and PPO** reach about a third of the goals in unseen mazes; DQN, A2C and SAC
  reach 13–16%. Every Rainbow and PPO seed beats every seed of the other three.
- The failures differ: Rainbow's robots are cautious (few crashes, many time-outs), DQN's are reckless (80% crash).
- Raw speed is not everything: A2C takes four times as many steps as PPO in the same time and does half as well.
- Seeds vary by up to 14 points for one algorithm, so a single seed could rank DQN above SAC or the reverse.
- None of them solves the task in a few minutes; longer training raises every curve.

To try your own settings (other algorithms, budgets, map types), edit `mazebots/config.py` and rerun
`run_comparison.py`."""),
]


def write(path):
    cells = []
    for n, (kind, text) in enumerate(CELLS):
        lines = [ln + "\n" for ln in text.strip("\n").split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": "markdown" if kind == "markdown" else "code", "id": f"cell-{n}", "metadata": {},
                "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    write(os.path.join(HERE, "comparison.ipynb"))
