# Robots in a maze: five RL algorithms, one task

![Five algorithms driving the same robots through the same unseen maze](media/comparison.gif)

Sixteen robots stand in a maze they have never seen. Each has a **LiDAR**, knows where its own goal is, and must get
there without touching a wall. Nobody tells them how: they learn by trial and error, with **reinforcement
learning**. This folder trains five algorithms on that task, gives each **the same training time**, measures them
on unseen mazes, and replays their behaviour.

Built with [fosvirta](https://github.com/ganesh-stem/fosvirta): its batched maze environment, LiDAR ray casting and
RL agents.

## Results

Success on 64 runs in unseen mazes at the end of training; mean of 3 seeds, with the individual seeds in brackets.

| Algorithm | Reached the goal | Crashed | Ran out of time | Training time per run |
|---|---|---|---|---|
| **Rainbow** | **32.3%** (32.8, 31.2, 32.8) | 15.1% | 52.6% | 3.6 min |
| **PPO** | **30.7%** (25.0, 34.4, 32.8) | 24.0% | 45.3% | 3.6 min |
| SAC | 15.6% (18.8, 14.1, 14.1) | 60.9% | 23.4% | 3.7 min |
| DQN | 13.5% (12.5, 7.8, 20.3) | 80.2% | 6.2% | 3.1 min |
| A2C | 13.5% (6.2, 20.3, 14.1) | 42.7% | 43.8% | 4.2 min |

![Success rate on unseen mazes during training](results/learning_curves.png)

![Final success rate per algorithm and seed](results/final_scores.png)

**What the run shows.**

- **Rainbow and PPO are clearly ahead**: about a third of the robots reach their goal in mazes they have never
  seen, against 13–16% for the other three. Their seeds agree with each other, so the gap is not luck.
- **They fail differently.** Rainbow's robots rarely crash (15%) but often run out of time: they have learned to be
  careful, not yet to find the way. DQN's robots crash 80% of the time: plain DQN learned to drive fast, not safely.
- **Rainbow is DQN plus five improvements**, and on this task those improvements more than double the success rate
  for the same training time.
- **A2C runs 155,000 steps per second and still loses.** Raw speed does not make up for its noisier updates; PPO,
  at a quarter of the speed, does twice as well.
- **SAC drives smoothly** (continuous steering) and its successful robots are the fastest to arrive, but at
  ~2,000 steps per second it sees only 300,000 steps in its time budget.
- **This is a hard task, and none of them solves it** in a few minutes: a third is where things stand, not a ceiling.
  Longer training would raise every number; the comparison is about what each method does with the same short budget.

The training times differ a little from the planned 150 seconds because they include the 10 evaluations made along
the way.

## Full-length videos

The GIFs on this page are short previews. The videos are full HD and play **every step of three unseen mazes**:

- [**All five side by side**](media/comparison.mp4), with a live scoreboard of robots that reached their goal or crashed
- Each algorithm on its own: [DQN](media/dqn.mp4), [Rainbow](media/rainbow.mp4), [PPO](media/ppo.mp4),
  [A2C](media/a2c.mp4), [SAC](media/sac.mp4)

## Each algorithm on its own

| DQN | Rainbow | PPO |
|---|---|---|
| ![DQN](media/dqn.gif) | ![Rainbow](media/rainbow.gif) | ![PPO](media/ppo.gif) |

| A2C | SAC |
|---|---|
| ![A2C](media/a2c.gif) | ![SAC](media/sac.gif) |

**Reading the animations.** Each robot is an arrow-shaped rover in its own colour, pointing where it is heading. Its
goal is the diamond of the same colour, which fills in when the robot arrives. The faint shaded area around a rover is
what its LiDAR can see, the dotted line is the route it has driven, and a red cross marks a crash. The bar at the bottom counts robots that reached their goal,
crashed, or are still on the way. The GIFs draw eight of the sixteen robots, the videos twelve.

## The task

| | |
|---|---|
| **World** | generated 37 × 37-cell mazes (fosvirta's `GridNavigation`, `map="maze"`, `size=40`); a new maze every training episode |
| **Robot sees** | 20 numbers: 16 LiDAR distances (range 8 cells), distance and bearing (sine, cosine) of its goal, time used |
| **Robot does** | DQN, Rainbow, PPO, A2C: 5 moves (ahead, ahead-left, ahead-right, turn left, turn right). SAC: continuous steering and speed |
| **Reward** | progress toward the goal *along the maze's shortest path*, minus a small cost per step; +10 for reaching the goal, −5 for a crash (which ends the episode) |
| **Episode** | at most 400 steps; the goal is at least 8 cells away |
| **Evaluation** | 64 runs (16 robots × 4 mazes) in mazes never used in training, acting greedily |

## The algorithms

| Algorithm | Family | Idea |
|---|---|---|
| **DQN** | value-based | learns how good each of the 5 moves is in each situation |
| **Rainbow** | value-based | DQN plus double Q-learning, duelling networks, prioritized replay, 3-step returns and distributional values |
| **PPO** | policy gradient | learns the probability of each move, with updates clipped to stay close to the previous policy |
| **A2C** | policy gradient | a simpler, synchronous actor-critic; very fast per step |
| **SAC** | actor-critic | for continuous actions: learns steering and speed directly, rewarded for staying exploratory |

**A fair comparison.** The algorithms differ about 80-fold in speed (A2C ~155,000 environment steps per second,
SAC ~2,000 on a laptop). Each gets the same **training budget**, about 150 seconds of learning per run, rather than the same number
of steps; the budgets in `mazebots/config.py` come from measured speeds. Each algorithm is trained with **3 seeds**,
because reinforcement-learning results vary a lot between seeds.

## Run it

```bash
pip install -r requirements.txt

python run_comparison.py --quick          # 1 seed, a tenth of the budget: a few minutes
python run_comparison.py                  # the full comparison: about an hour on a laptop
python run_comparison.py --algorithms PPO SAC --seeds 0 1 2 3
python run_comparison.py --replay-only    # redraw the animations from the saved models
```

The notebook [`comparison.ipynb`](comparison.ipynb) walks through the results, the animations, and a short training
run of your own. `fosvirta` runs on Linux x86-64 (on Windows, use WSL2) with Python 3.10–3.13.

To change the task or the algorithms, edit `mazebots/config.py`: the map type (`maze`, `rooms`, `caves`,
`obstacles`, `open`), its size, the number of LiDAR rays, the budgets, or any `fosvirta.rl.Agent` option per
algorithm.

## What is in this folder

| Path | |
|---|---|
| `run_comparison.py` | the command-line script: train, evaluate, plot, animate |
| `comparison.ipynb` | the notebook |
| `mazebots/config.py` | the algorithms, their budgets, the task |
| `mazebots/envs.py` | building environments and agents |
| `mazebots/training.py` | training with a learning curve |
| `mazebots/evaluate.py` | success rate on unseen mazes |
| `mazebots/record.py` | running an agent and recording every step |
| `mazebots/theme.py`, `scene.py`, `draw.py`, `animate.py` | the look: colours, the glowing arena, rovers, LiDAR view and tracks, GIF writing |
| `mazebots/video.py` | the full-length MP4 videos and their live scoreboard |
| `mazebots/plots.py` | the charts |
| `results/` | `results.json` (every checkpoint of every run) and the charts |
| `models/` | the best trained agent of each algorithm (`fosvirta.rl.load(path)`) |
| `media/` | the animations: short GIF previews and full-HD MP4 videos |

## Acknowledgments

This project is built on **[fosvirta](https://github.com/ganesh-stem/fosvirta)**, an analytics and machine-learning
engine. The maze environment, the LiDAR ray casting and all five reinforcement-learning algorithms (DQN, Rainbow,
PPO, A2C and SAC) come from fosvirta; this folder adds the experiment, the evaluation and the visuals.
Documentation: [ganesh-stem.github.io/fosvirta](https://ganesh-stem.github.io/fosvirta/).

## License

The code is under the [MIT License](LICENSE). The videos, GIFs, charts, results and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them freely, crediting
"Robots in a maze, by Ganesh Sharma". fosvirta itself has [its own license](https://github.com/ganesh-stem/fosvirta).
