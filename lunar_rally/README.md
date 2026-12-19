# Lunar Rally

[Watch the silent 1080p race and test results](media/rally.mp4)

![The first test map](media/preview.gif)

Can a rover trained to avoid craters beat a controller that plans ahead? In this experiment, obstacle-aware PPO was fastest on average. The hybrid kept the largest minimum distance from a crater across the whole test set.

## Results on 20 unseen maps

| Controller | Mean finish time | Crater-free finishes | Smallest clearance |
|---|---:|---:|---:|
| PPO | 42.610 s | 20 of 20 | 0.185 m |
| PPO + MPPI | 42.965 s | 20 of 20 | 0.248 m |
| CEM | 45.470 s | 20 of 20 | 0.159 m |
| MPPI | 47.100 s | 20 of 20 | 0.146 m |

Every controller completed every course with zero crater exposure. Clearance measures the closest approach of the rover center to a crater boundary over all line segments, including between simulation ticks. The video shows the first test map (seed 2000), then a summary across all 20 maps. The lead rover determines the lap counter.

## What PPO learned

The [Fosvirta](https://ganesh-stem.github.io/fosvirta/) PPO agent trained for 2,097,152 transitions across 128 parallel environments. Each episode randomizes the heading, goal distance and a crater near the direct route. In 20 percent of episodes the crater is shifted well away from the route. PPO sees goal bearing and range plus the proximity and relative position of one relevant crater selected from the map. It commands forward speed and turn rate.

Reward is twice the distance gained toward the goal, minus 0.06 per tick. Arrival earns 5. Entering a crater costs 14 and ends a training episode. A growing penalty within 0.5 m of the rim encourages a buffer. During evaluation, entering a crater counts toward exposure and the rover can continue. The training log records arrivals, contacts and timeouts in blocks of 131,072 transitions.

## Controllers and test design

- PPO uses the saved policy with exploration disabled.
- MPPI samples 96 action sequences over 18 ticks and penalizes crater contact and proximity.
- CEM uses Fosvirta's cross-entropy weighting with three rounds of 32 samples and adaptive spread.
- PPO + MPPI adds an 18-step rollout of the same obstacle-aware policy to MPPI's candidates at every tick. The inset compares that gold proposal with the actual subsequent green path, which includes replanning. Future positions are used only during replay.

All four use identical planar unicycle dynamics, 0.1 s ticks, maximum speed 5 m/s and maximum turn rate 2.4 rad/s. The planners see all craters. PPO receives a compressed local observation. The rover center must pass within 1.2 m of each checkpoint. Red circles mark hazardous zones of radius 1.15 m. Other terrain is decorative.

Training used random single-goal episodes with seed 10 and policy seed 42. Three validation layouts used seeds 100 to 102. The frozen model was evaluated on seeds 2000 to 2019. Each seed varies 11 checkpoint locations and selects eight legs for randomized crater placement. Each controller drives the same two laps independently on each map. The planner seed also varies by map.

These are simulated times. The hybrid requires extra inference calls. The maps are variations on one circuit and the study uses one trained policy, so the small time difference does not establish a general winner.

## Reproduce

Training and evaluation require NumPy and Fosvirta with control support (tested in WSL). Rendering requires NumPy, Pillow, FFmpeg on PATH and Arial or DejaVu Sans.

    python race.py --train --validate
    python race.py
    python verify.py
    python record.py

The first command replaces ppo.fvrl and training.json. Skip it to use the included policy. The second writes per-map layouts and scores to results.json and the first race to runs.json. The verifier checks the recorded trajectory and the 80 reported scores. Rendering can run separately from saved JSON files.
