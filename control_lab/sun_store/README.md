# Sun Store

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

Dispatch a battery over four days of variable sun and time-of-use prices. The rule stores excess and discharges at any deficit. Reward equals negative import and battery wear costs, with a small credit for exports.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | -53.612 | 24 |
| A2C | -111.379 | 4 |
| DQN | -53.794 | 20 |
| Rule | -53.765 | Fixed |

PPO scored higher than Rule in 150 trials, lower in 106 and tied in 0. Their mean difference was 0.153 points. A descriptive 95% paired bootstrap interval for that difference is [0.077, 0.235]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py sun_store --epochs 32
    python render.py sun_store

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
