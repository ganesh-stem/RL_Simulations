# Floodgate

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

Choose reservoir discharge using current storage and an inflow forecast. The rule opens the gate after storage rises. Spill, high downstream discharge and deviation from target storage reduce the score.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 105.966 | 28 |
| A2C | 83.625 | 32 |
| DQN | 102.971 | 32 |
| Rule | 81.874 | Fixed |

PPO scored higher than DQN in 219 trials, lower in 37 and tied in 0. Their mean difference was 2.995 points. A descriptive 95% paired bootstrap interval for that difference is [2.556, 3.434]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py floodgate --epochs 32
    python render.py floodgate

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
