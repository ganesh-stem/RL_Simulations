# Europa Ice Survey

[Watch the survey](mission.mp4)

![Four ice survey routes](preview.png)

A skimmer must collect five samples in sequence. Each step, it can thrust forward, reverse or coast along each axis. Random drag determines how long the skimmer slides after braking. The controllers observe the active beacon relative to the vehicle, velocity and drag. Entering a radius of 1.35 simulation units collects the sample. The vehicle stops after five samples.

The pursuit rule pushes toward the active site without compensating for momentum. Training rewards progress and samples and charges for time and thrust.

## Results across 256 matched missions

| Pilot | Mission success rate | Average steps on successful missions | Average thrust pulses per attempt |
|---|---:|---:|---:|
| PPO | 100% (256/256) | 73.43 | 115.56 |
| A2C | 100% (256/256) | 75.88 | 151.76 |
| DQN | 98.8% (253/256) | 81.75 | 109.80 |
| Pursuit rule | 81.6% (209/256) | 94.31 | 188.91 |

A mission succeeds when the skimmer collects all five samples within 128 steps. The step average excludes timeouts. The thrust average includes all attempts, with one pulse per active axis per step. Pulse count is a proxy for energy use.

![Successful surveys and mean resource use](results.png)

## Reproduce the experiment

The three agents use [Fosvirta](https://pypi.org/project/fosvirta/) and the [Control Lab training code](../../control_lab/lab.py). Each trained for 655,360 transitions with one training seed. Validation selected a checkpoint every four epochs by comparing mean scores. The final comparison used 256 paired scenarios with test seed 847612. The video shows the first three.

Keep the sibling control_lab folder. From space_missions, use NumPy and Fosvirta on Linux or WSL to verify the saved models. Run the renderer with NumPy, Pillow, FFmpeg and Arial or DejaVu Sans.

    python mission.py --verify europa
    python record.py europa

To retrain and replace the saved checkpoints and results, run python mission.py europa before rendering.
