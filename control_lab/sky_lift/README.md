# Sky Lift

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

An express lift moves one floor or opens its doors to collect up to six riders. Collected riders exit the queue immediately. Demand shifts between upper and lower floors. The rule heads to the longest queue. Reward counts riders collected minus waiting and movement costs.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 28.074 | 28 |
| A2C | -80.155 | 32 |
| DQN | 28.163 | 28 |
| Rule | -9.147 | Fixed |

DQN scored higher than PPO in 131 trials, lower in 125 and tied in 0. Their mean difference was 0.089 points. A descriptive 95% paired bootstrap interval for that difference is [-0.573, 0.748]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py sky_lift --epochs 32
    python render.py sky_lift

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
