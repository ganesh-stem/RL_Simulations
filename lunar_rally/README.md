# Lunar Rally

[Watch the silent 1080p replay](media/rally.mp4)

![Four rovers approaching the same craters](media/preview.gif)

Can a learned steering policy help a planner reach checkpoints faster without entering a crater?

## How they work together

A [Fosvirta](https://ganesh-stem.github.io/fosvirta/) PPO policy learns to drive toward a goal from the relative bearing and distance. It trains for 524,288 transitions on open ground. Progress and reaching a goal earn reward. The policy has no crater sensor.

Every 0.1 seconds, the hybrid rolls PPO forward for 18 steps toward the current checkpoint. It gives that speed and turn sequence to Fosvirta MPPI as an extra candidate. MPPI scores the proposal alongside its sampled plans using the crater map, blends controls and executes only the first action. The loop starts again from the resulting position. PPO can supply a fast line on open ground while MPPI can steer around hazards.

In the replay inset, gold shows the PPO proposal at that instant. Green shows what the hybrid actually did over the following 1.8 seconds, including replanning and checkpoint changes. This green trace is computed after the race and never fed into the controller.

## Experiment

Two laps, 24 ordered checkpoints. Each vehicle uses the same planar unicycle dynamics, maximum speed 5 m/s and maximum turn rate 2.4 rad/s. Rovers run independently. Red circles are the only hazardous zones. The lunar texture is decorative. Vehicle centers must come within 1.2 m of each checkpoint. Any time spent inside a 1.15 m crater zone counts as exposure. A clean finish outranks an exposed finish, then lower time wins.

| Controller | Replay time | Mean time | Mean exposure |
|---|---:|---:|---:|
| PPO + MPPI | 44.3 s | 45.04 s | 0 s |
| CEM | 45.8 s | 45.82 s | 0 s |
| MPPI | 47.2 s | 47.62 s | 0 s |
| PPO | 40.4 s | 40.40 s | 6.6 s |

The replay uses seed 19. Means use planner seeds 19 through 23 on one fixed course with one PPO checkpoint. PPO alone is deterministic. Exposure is sampled every 0.1 s. The replay verifier also checks line segments between samples.

MPPI uses 96 random sequences per tick. CEM uses the cross-entropy weighting option in Fosvirta with three rounds of 32 samples and adaptive spread. Both use the same horizon and costs. The hybrid adds one learned sequence to MPPI and incurs 18 extra policy calls per tick. These are simulated race times, not computation times. The experiment measures the effect of adding this proposal on this course. It does not establish that PPO beats other proposal generators or that the controllers are safe on unfamiliar terrain.

## Reproduce

Run from this directory. Training and planning need NumPy and Fosvirta with control support (tested in WSL). Rendering needs NumPy, Pillow, FFmpeg on PATH and Arial or DejaVu Sans. The saved replay can be rendered without Fosvirta.

    python race.py --train
    python verify.py
    python record.py

Omit --train to evaluate the saved ppo.fvrl. The simulation writes runs.json with the first replay and results.json with one entry per seed in ascending order. Each controller entry in results.json contains checkpoints reached, exposed ticks and elapsed ticks. Rendering produces the silent MP4, GIF and still in media.
