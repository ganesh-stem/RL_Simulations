# Ice Guard

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

A keeper moves vertically against pucks bouncing off the boards. The rule follows the current puck height. Each save earns five points and each miss loses five. Tracking error adds a small penalty.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 34.471 | 28 |
| A2C | 27.713 | 32 |
| DQN | 34.701 | 32 |
| Rule | 20.135 | Fixed |

DQN scored higher than PPO in 44 trials, lower in 212 and tied in 0. Their mean difference was 0.230 points. A descriptive 95% paired bootstrap interval for that difference is [-0.132, 0.633]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py ice_guard --epochs 32
    python render.py ice_guard

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
