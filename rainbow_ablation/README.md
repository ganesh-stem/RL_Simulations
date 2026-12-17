# From DQN to Rainbow, one piece at a time

![Six variants on the same unseen maze, from plain DQN (1) to Rainbow (6)](media/preview.gif)

In [maze_robots](../maze_robots), Rainbow reached about 32% of its goals in unseen mazes and plain DQN about 14%.
Rainbow is DQN plus five pieces. **Which of them makes the difference?** This experiment starts from plain DQN and
adds Rainbow's pieces one at a time, training every variant for the same 2.3 million steps on the same maze task.

Built with [fosvirta](https://github.com/ganesh-stem/fosvirta): every piece is an option of its DQN agent, and its
`rainbow` preset is exactly the last variant.

## Results

Robots reaching their goal in unseen mazes (64 runs: 16 robots in each of 4 mazes), at the end of training; mean of
3 seeds.

| Variant | Adds | Reached the goal | Crashed | Ran out of time | Training time |
|---|---|---|---|---|---|
| 1 DQN | plain deep Q-learning | 8% (11, 9, 5) | 89% | 3% | 21 s |
| 2 + Double | double Q-learning: less over-optimistic values | 17% (13, 20, 17) | 81% | 2% | 23 s |
| 3 + Dueling | a dueling network: state value and action advantages apart | 10% (5, 9, 16) | 86% | 4% | 27 s |
| 4 + Prioritized | prioritized replay: replay surprising experience more often | 15% (11, 16, 19) | 78% | 7% | 29 s |
| 5 + 3-step | 3-step returns: rewards propagate faster | 13% (17, 8, 14) | 77% | 10% | 29 s |
| **6 + Distributional** | distributional values (C51): this is Rainbow | **35%** (44, 33, 30) | **12%** | 53% | 135 s |

![The ladder](results/ladder.png)

![Where the robots end up](results/outcomes.png)

![What each piece costs](results/cost.png)

![Learning curves](results/learning_curves.png)

**What the run shows**

- **One piece does most of the work: distributional values.** Steps 2 to 5 move the success rate around between
  8% and 17%, within the spread of the seeds. Adding distributional values lifts it to 35%, and every one of its
  seeds (30–44%) beats every seed of every earlier variant.
- **It changes how the robots behave, not only how often they arrive.** Before it, 77–89% of the robots crash.
  With it, only 12% crash; most of the rest are still on their way when time runs out (53%). The earlier variants
  mostly end in a wall; the distributional agent mostly stays clear of walls, even when it does not find the goal.
- **It is also the expensive piece.** For the same number of steps, the distributional variant takes 135 seconds
  against 21–29 seconds for the others: it learns a whole distribution of 51 values for every action instead of one.
- **The result agrees with maze_robots,** where Rainbow with this budget reached 32%.

**A caution about ladders.** The pieces are added in one order, and each variant keeps all the pieces before
it. The ladder shows what each piece adds *on top of the
others*; it does not show what distributional values would do alone, or how the pieces interact in another order.

## Videos

The GIF above is a short preview. The [**full-HD video**](media/ladder.mp4) (1920 × 1080) plays all six variants
side by side in the same three unseen mazes, every step.

Each robot is an arrow in its own colour; its goal is the diamond of the same colour, filled in when reached. The
shaded area is what its LiDAR sees, the dotted line its route, and a red cross a crash.

## The task

The task of [maze_robots](../maze_robots): 16 robots with 16 LiDAR rays in generated mazes (37 × 37 cells), a goal
at least 8 cells away, 5 moves, a reward for progress along the maze's shortest path, +10 at the goal, −5 for a
crash, at most 400 steps. A new maze every training episode; tests in 4 mazes never used in training.

| Variant | fosvirta options (on `Agent("dqn", ...)`) |
|---|---|
| 1 | none |
| 2 | `double_q=True` |
| 3 | `+ dueling=True` |
| 4 | `+ prioritized=True` |
| 5 | `+ n_step=3` |
| 6 | `+ distribution="categorical"` (identical to `Agent("rainbow", ...)`) |

## Run it

```bash
pip install -r requirements.txt

python run_experiment.py                  # 6 variants x 3 seeds (about 20 minutes, plus the video)
python run_experiment.py --quick          # a tenth of the budget, 1 seed
python run_experiment.py --replay-only    # redraw the GIF and video from the saved models
```

To try another ladder (another order, or one piece alone), edit `ablation/config.py`.

## What is in this folder

| Path | |
|---|---|
| `run_experiment.py` | train every variant, plot, animate |
| `ablation/config.py` | the six variants, the budget and the task |
| `ablation/envs.py`, `training.py`, `evaluate.py` | environments and agents; training; tests in unseen mazes |
| `ablation/record.py`, `theme.py`, `scene.py`, `draw.py`, `animate.py`, `video.py` | recording, the look, GIF and video |
| `ablation/plots.py` | the charts |
| `results/` | `results.json` (every checkpoint of every run) and the charts |
| `models/` | the best seed of each variant (`fosvirta.rl.load(path)`) |
| `media/` | the GIF preview and the full-HD video |

## Acknowledgments

This project is built on **[fosvirta](https://github.com/ganesh-stem/fosvirta)**, an analytics and machine-learning engine.

## License

The code is under the [MIT License](LICENSE). The videos, GIFs, charts, results and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them freely, crediting
"From DQN to Rainbow, one piece at a time, by Ganesh Sharma". fosvirta itself has
[its own license](https://github.com/ganesh-stem/fosvirta).
