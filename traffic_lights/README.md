# Traffic lights run by reinforcement learning

![Three intersections with the same traffic: a fixed timer, a queue rule and a learned controller](media/preview.gif)

Every evening the busy direction at a crossroads changes: a north-south rush, then east-west, then quiet. A fixed
timer cannot follow it. A simple rule that watches the queues can. Can a controller **learn** to run the lights
better than both, just from how long the cars wait?

Three controllers run the same intersection with the **same cars arriving at the same moments**:

- **Fixed timer**: green for a set time each way (its best setting, 15 s, found by trying 8 to 40 s);
- **Queue rule**: switch when more cars are stopped at the red lights than at the green, by a margin (its best
  margin, 6 cars, found by trying 0 to 8);
- **Learned (PPO)**: decides every second whether to keep the green or switch, from what it sees of the queues.

Both hand-written controllers were tuned on traffic that is used neither for training nor for testing.

Built with [fosvirta](https://github.com/ganesh-stem/fosvirta): its PPO agent, trained on an intersection simulated
in NumPy.

## Results

Average wait per car over 320 new 10-minute episodes (traffic never seen in training or tuning):

| Controller | Average wait per car | Cars through in 10 min | Longest queue beyond the road (mean) |
|---|---|---|---|
| Fixed timer (15 s each way) | 12.1 s | 465 | 2.5 cars |
| Queue rule (margin 6) | 6.0 s | 470 | 0.05 cars |
| **Learned (PPO)** | **5.1 s** | 471 | 0.01 cars |

![Average wait per car](results/waits.png)

![Learning curve](results/learning_curve.png)

**What the run shows**

- **The learned controller is best,** with 5.1 seconds of waiting per car: 58% less than the best fixed timer and
  15% less than the best queue rule.
- **Adapting is most of the gain.** Simply watching the queues halves the wait of the fixed timer (12.1 → 6.0 s);
  learning adds a further 0.9 s.
- **It is also steadier.** Across the test episodes the learned controller's wait varies little (the dots in the
  chart), while the fixed timer has bad episodes of 20–40 seconds when a rush meets the wrong timing.
- **It learns quickly.** All three training seeds beat the tuned queue rule within 600,000 steps (about 18 seconds
  of training) and end between 5.0 and 5.1 s after 3 million steps (about 90 seconds).

## Videos

The GIF above is a short preview. The [**full-HD video**](media/intersection.mp4) (1920 × 1080, 61 s) plays the
same 10 minutes of traffic at the three intersections at ten times speed, with a live chart of the cars waiting.

The intersections are drawn in isometric 2.5D at night. Cars are small boxes that turn from blue to yellow to red
the longer they have been stopped; each lamp shows its lane's light (green, amber during the change, red); a
"+N" badge counts the cars queued beyond the edge of the picture.

## The task

| | |
|---|---|
| **Intersection** | four one-lane approaches of 30 cells (one car length each); cars move one cell per second when the cell ahead is free |
| **Lights** | two phases (north-south, east-west); at least 5 s of green; 3 s of all-red between phases |
| **Traffic** | random arrivals; each 10-minute episode strings together three 200-second periods, each drawn from: north-south rush, east-west rush, balanced, one heavy lane (rates scaled by ±15%) |
| **The controller sees** | per lane: cars near the stop line, cars on the approach, stopped cars, cars queued beyond the road; the current phase, whether it is changing, and the time since the last change |
| **The controller does** | keep the green, or switch |
| **Reward** | minus the number of cars stopped this second (divided by 20) |
| **Training** | PPO on 32 intersections at once, 3 million steps, 3 seeds |

## Run it

```bash
pip install -r requirements.txt

python run_experiment.py                  # 3 seeds (about 20 minutes with the video)
python run_experiment.py --quick          # a fifth of the budget, 1 seed
python run_experiment.py --replay-only    # redraw the GIF and video from the saved model
```

To change the traffic or the rules of the lights, edit `traffic/config.py`.

## What is in this folder

| Path | |
|---|---|
| `run_experiment.py` | train, compare with the hand-written controllers, plot, animate |
| `traffic/config.py` | the intersection, traffic patterns, light rules, tuned settings, budget |
| `traffic/intersection.py` | the batched four-way intersection |
| `traffic/controllers.py` | the fixed timer and the queue rule |
| `traffic/training.py`, `evaluate.py` | training the PPO controller; average wait per car |
| `traffic/record.py`, `iso.py`, `scene.py`, `draw.py`, `video.py` | recording, the isometric scene, GIF, video and still |
| `traffic/plots.py` | the charts |
| `results/` | `results.json` (every checkpoint and the final comparison) and the charts |
| `models/lights.fvrl` | the trained controller (`fosvirta.rl.load(path)`) |
| `media/` | the GIF preview, a still and the full-HD video |

## Acknowledgments

This project is built on **[fosvirta](https://github.com/ganesh-stem/fosvirta)**, an analytics and machine-learning engine.

## License

The code is under the [MIT License](LICENSE). The videos, GIFs, charts, results and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them freely, crediting
"Traffic lights run by reinforcement learning, by Ganesh Sharma". fosvirta itself has
[its own license](https://github.com/ganesh-stem/fosvirta).
