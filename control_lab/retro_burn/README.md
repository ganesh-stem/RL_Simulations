# Retro Burn

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

Throttle a vertical lander under gravity. The rule brakes using stopping distance. Reward tracks a height-dependent target speed and a touchdown below 2.5 m/s. Fuel and hard impacts cost points.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 13.519 | 44 |
| A2C | 12.360 | 48 |
| DQN | 12.566 | 20 |
| Rule | 7.941 | Fixed |

PPO scored higher than DQN in 246 trials, lower in 10 and tied in 0. Their mean difference was 0.952 points. A descriptive 95% paired bootstrap interval for that difference is [0.886, 1.019]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py retro_burn --epochs 48
    python render.py retro_burn

Each agent trained for 48 epochs with 786,432 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
