# Fire Watch

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

Choose one of four zones for each water drop. Wind shifts the growth rate and a hot zone heats its eastern neighbor. The rule always attacks the hottest zone. Reward penalizes total heat and critical zones. This is an abstract resource allocation model.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 77.280 | 24 |
| A2C | 71.951 | 32 |
| DQN | 77.413 | 32 |
| Rule | 78.078 | Fixed |

Rule scored higher than DQN in 188 trials, lower in 68 and tied in 0. Their mean difference was 0.665 points. A descriptive 95% paired bootstrap interval for that difference is [0.461, 0.873]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py fire_watch --epochs 32
    python render.py fire_watch

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
