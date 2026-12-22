# Orbit Link

[Watch the silent comparison](simulation.mp4)

![Four controllers](preview.png)

A satellite charges in sunlight and spends energy on imaging and radio use. Its buffer holds ten images. The rule images whenever it cannot transmit. Each delivered image earns a point. Wasted commands and depleted batteries cost points.

## Results

| Controller | Mean score | Selected epoch |
|---|---:|---:|
| PPO | 31.324 | 32 |
| A2C | 28.504 | 8 |
| DQN | 31.319 | 24 |
| Rule | 23.271 | Fixed |

PPO scored higher than DQN in 65 trials, lower in 132 and tied in 59. Their mean difference was 0.005 points. A descriptive 95% paired bootstrap interval for that difference is [-0.046, 0.055]. This measures scenario variation for the selected checkpoints only.

Higher scores are better. The video shows the first trial with a summary of all 256 trials at the end.

## Reproduce

From the control_lab directory run these commands with the dependencies described in the [collection notes](../README.md).

    python lab.py orbit_link --epochs 32
    python render.py orbit_link

Each agent trained for 32 epochs with 524,288 transitions. The test batch used seed 781234. The environment, rule and reward are in env.py. The drawing code is in scene.py. The saved policies are pilot.fvrl (PPO), a2c.fvrl and dqn.fvrl. The validation curve and complete test scores are in results.json. Recorded states are in replay.json.
