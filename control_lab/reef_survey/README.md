# Reef Survey

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

A sub follows a sinusoidal reef with vertical currents. It senses upcoming terrain. The rule responds to current depth error. Reward favors 3 m clearance and penalizes seabed contact and power use.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 120.261 | 32 |
| A2C | 115.475 | 32 |
| DQN | 120.029 | 32 |
| Rule | 107.234 | Fixed |

PPO scored higher than DQN in 162 trials, lower in 94 and tied in 0. Their mean difference was 0.232 points. A descriptive 95% paired bootstrap interval for that difference is [0.159, 0.307]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py reef_survey --epochs 32
    python render.py reef_survey

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
