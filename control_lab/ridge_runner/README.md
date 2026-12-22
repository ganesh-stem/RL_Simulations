# Ridge Runner

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

The motor is too weak for a direct climb. The rule pushes with the velocity. Reward tracks gains in mechanical energy and pays a summit bonus, with a step cost while driving.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 10.184 | 24 |
| A2C | 9.996 | 8 |
| DQN | 10.168 | 8 |
| Rule | 9.678 | Fixed |

PPO scored higher than DQN in 199 trials, lower in 57 and tied in 0. Their mean difference was 0.017 points. A descriptive 95% paired bootstrap interval for that difference is [-0.252, 0.264]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py ridge_runner --epochs 32
    python render.py ridge_runner

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
