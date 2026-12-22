# Balance Beam

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

A motor tilts a beam with angular inertia. The target jumps every 32 ticks. The rule tilts toward the target without compensating for ball speed. Reward favors small position error and slow motion.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 105.347 | 32 |
| A2C | 88.300 | 32 |
| DQN | 104.248 | 32 |
| Rule | 66.725 | Fixed |

PPO scored higher than DQN in 206 trials, lower in 50 and tied in 0. Their mean difference was 1.099 points. A descriptive 95% paired bootstrap interval for that difference is [0.932, 1.261]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py balance_beam --epochs 32
    python render.py balance_beam

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
