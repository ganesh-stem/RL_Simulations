# Harbor Crane

[Watch the silent 1080p comparison](media/crane.mp4)

![Three controllers moving suspended cargo](media/preview.gif)

Moving the trolley is easy. Stopping it leaves the container swinging. Can a reinforcement learning agent learn when to brake and how to damp the swing?

## Results

Each controller faced the same 256 held-out lifts. The movie shows the first three in test order and ends with the full benchmark.

| Controller | Secured | Mean time including timeouts | Mean peak sway |
|---|---:|---:|---:|
| PPO | 228 of 256 | 12.21 s | 14.4 degrees |
| A2C | 177 of 256 | 14.18 s | 16.1 degrees |
| State Feedback Controller | 173 of 256 | 14.71 s | 20.6 degrees |

PPO had the highest completion rate and smallest mean peak sway on this test set. A timeout counts as 22 seconds. Peak sway is the largest absolute cable angle sampled after a control step in each lift. The chart below each crane shows recent sway relative to vertical.

## Rules and dynamics

A horizontal trolley carries a pendulum on a fixed cable. Each lift randomizes the starting position, target, initial sway, cable length (3 to 7 m), and the phase and strength of a two-frequency wind disturbance. Wind is expressed as horizontal acceleration on the load. The trolley has a speed cap of 3 m/s and an acceleration limit of 2.5 m/s squared. Each 0.1 s decision advances four physics substeps.

To secure a load, the controller must keep all of these conditions true for ten consecutive ticks.

- The load center is within 0.35 m of the target.
- Trolley and horizontal load speeds are each at most 0.25 m/s.
- Absolute sway is at most 0.06 radians (about 3.4 degrees).

The green stripe marks the target. Finished panels freeze at the time of success. The task ends at stable horizontal alignment. The crane does not lower the container. The harbor is illustrative and the equations omit 3D motion, rope elasticity and contact.

## Controllers

[Fosvirta](https://pypi.org/project/fosvirta/) trains PPO and A2C. NumPy implements the environment and the state feedback baseline. The learned policies observe trolley position error, speed, cable angle and angular velocity, cable length, wind and hold progress. Reward combines trolley progress, load error, time, sway and bonuses for alignment and success.

The feedback controller commands acceleration from position error, trolley velocity, angle and angular velocity. It does not use wind or length directly. Its four gains were selected from 36 combinations by mean capped time on 128 validation lifts (seed 83).

Each agent trained for 2,621,440 transitions across 128 parallel environments (environment seed 42, model seed 7). Every 131,072 transitions, the same validation lifts selected the best checkpoint. PPO peaked at 393,216 transitions and degraded substantially later. A2C peaked at 2,621,440. The training files contain block counts and validation times in seconds.

The final test uses seed 9146, separate from training, validation and initial development runs. These results describe one training seed per agent and one simulated task. They do not establish general superiority or real equipment performance.

## Reproduce

From this directory, training and evaluation use NumPy and Fosvirta (tested in WSL). Verification requires NumPy. Rendering also needs Pillow, FFmpeg on PATH and Arial or DejaVu Sans.

    python experiment.py --train
    python verify.py
    python record.py

Omit --train to evaluate the supplied .fvrl checkpoints. The experiment overwrites results.json and replay.json. A tick count of 221 indicates timeout. The verifier replays the actions for all nine recorded trajectories and checks their states, hold counts, finish times and peak sway. The renderer reads saved JSON and works without Fosvirta.
