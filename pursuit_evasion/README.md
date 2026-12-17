# Pursuit-evasion: three chasers learn to corner an evader faster than any of them

![The naive team (left) and the learned team (right) on the same arenas](media/preview.gif)

An evader runs 20% faster than any chaser, so one chaser alone can never catch it. Three chasers that each run
straight at it catch it only when it happens to trap itself. Can three chasers **learn to work as a team**?
Here they share one PPO policy, each seeing the world from its own position, and they are rewarded together when
any of them makes the catch.

Built with [fosvirta](https://github.com/ganesh-stem/fosvirta): its PPO agents, trained on a batched arena written
in NumPy.

## Results

Measured on 1,024 new episodes (arenas and starts never used in training):

| Team | Evaders caught | Mean time to the catch |
|---|---|---|
| **Learned team (PPO)** | **98.9%** | 6.4 s |
| Naive team (each chaser runs straight at the evader) | 37.4% | 6.2 s |

![Learning curve](results/learning_curve.png)

![How fast each team catches the evader](results/capture_times.png)

**What the run shows**

- **The learned team almost always wins.** It catches the evader in 98.9% of new episodes, against 37.4% for the
  naive team.
- **The difference is not speed but cornering.** Both teams make their first catches after about 5–6 seconds.
  After that the naive team stops catching anything: once the evader slips along a wall it is faster than every
  chaser. The learned team keeps closing the escape routes and goes on catching evaders long after that.
- **It learns fast.** All three training seeds passed 94% within 750,000 chaser-steps (about 15 seconds of
  training). Each seed trained for 4 million chaser-steps, about 80 seconds.
- **About the evader:** it follows a simple rule (look 4 steps ahead in 16 directions, run to the point farthest
  from the nearest chaser, keep clear of walls and pillars). A smarter evader would make the problem harder; this
  experiment shows what coordination buys against a fast but simple-minded one.

## Videos

The GIF above is a short preview. The [**full-HD video**](media/pursuit.mp4) (1920 × 1080, 72 s) plays eight
episodes side by side, the same arena and starts for both teams, with a running tally: the naive team catches the
evader in 2 of the 8, the learned team in all 8.

The chasers are the warm arrows (the faint ring around each is its catching reach), the evader is the blue diamond,
the dotted lines are their tracks, and the round pillars are obstacles. A ring of light marks the catch.

## The task

| | |
|---|---|
| **Arena** | 20 × 20 with 5 round pillars (radius 0.8–1.6), placed anew every episode |
| **Speeds** | chasers 4.0 units/s, the evader 4.8 units/s; 10 steps per second |
| **Catch** | a chaser within 0.7 units of the evader; an episode lasts at most 30 s |
| **Each chaser sees** | 16 numbers: the evader relative to it and its velocity, its own position, its two teammates relative to it, the nearest pillar, the evader's position, the time used |
| **Each chaser does** | move in one of 8 directions |
| **Reward** | shared: +10 for a catch, −0.01 per step, plus 0.05 per unit of distance a chaser closes on the evader |
| **Training** | one PPO policy for all three chasers, 32 arenas at once (96 chasers), 4 million chaser-steps, 3 seeds |

## Run it

```bash
pip install -r requirements.txt

python run_experiment.py                  # 3 seeds (a few minutes, plus the video)
python run_experiment.py --quick          # a quarter of the budget, 1 seed
python run_experiment.py --replay-only    # redraw the GIF and video from the saved model
```

To change the game, edit `pursuit/config.py`: speeds, arena, pillars, rewards, the budget.

## What is in this folder

| Path | |
|---|---|
| `run_experiment.py` | train, compare with the naive team, plot, animate |
| `pursuit/config.py` | the arena, speeds, rewards and budget |
| `pursuit/arena.py` | the batched pursuit-evasion environment |
| `pursuit/evader.py` | the scripted evader |
| `pursuit/baseline.py` | the naive team |
| `pursuit/training.py`, `evaluate.py` | training the shared policy; capture rate and time |
| `pursuit/record.py`, `theme.py`, `draw.py`, `video.py` | recording episodes, the look, the GIF and the video |
| `pursuit/plots.py` | the charts |
| `results/` | `results.json` (every checkpoint and the final comparison) and the charts |
| `models/chasers.fvrl` | the trained team (`fosvirta.rl.load(path)`) |
| `media/` | the GIF preview, a still and the full-HD video |

## Acknowledgments

This project is built on **[fosvirta](https://github.com/ganesh-stem/fosvirta)**, an analytics and machine-learning engine.

## License

The code is under the [MIT License](LICENSE). The videos, GIFs, charts, results and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them freely, crediting
"Pursuit-evasion: learning to corner a faster evader, by Ganesh Sharma". fosvirta itself has
[its own license](https://github.com/ganesh-stem/fosvirta).
