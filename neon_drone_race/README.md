# Neon Drone Race

![PPO, A2C and DQN racing side by side](media/preview.gif)

Watch [the championship with sound](media/championship.mp4) or [the silent cut](media/race.mp4). No controls or installation required.

Three [Fosvirta](https://ganesh-stem.github.io/fosvirta/) agents steer through the same 24 gaps per heat. Forward speed is fixed. Each pilot sees lateral error, velocity, wind and a gate timer. It can thrust left, coast or thrust right. Momentum carries across gates. Dusk gives 16 decisions per gate, Surge gives 12 and Tempest gives 8. The wind display uses thousandths of a track half-width per tick squared.

## Recorded competition

| Agent | Dusk | Surge | Tempest | Total |
|---|---:|---:|---:|---:|
| PPO |2320|2146|1790|6256|
| DQN |2269|2040|1630|5939|
| A2C |2290|2115|1532|5937|

Points decrease linearly from 100 at center to 50 at the edge, rounded to whole points. A miss earns zero. The colored marks under each lane show hits and red marks show misses. The soundtrack pans successful gate chimes to match the lanes.

The movie shows course 0 from evaluation seed 2026 at each difficulty. All heats reuse gate locations with different wind strengths. The trajectories are recorded from saved policies with exploration disabled. Animation interpolates between simulation ticks.

## Mean gates cleared out of 24 across 128 evaluation courses

| Agent | Dusk | Surge | Tempest |
|---|---:|---:|---:|
| PPO |24|23.38|18.50|
| DQN |24|23.43|18.91|
| A2C |24|23.36|18.35|

This is one training seed per algorithm, not a general ranking. Each pilot trained on 128 parallel environments for 20 episodes each (761,856 transitions per agent), with two 32-unit hidden layers. Training penalizes distance and speed and rewards crossing inside a gate. Competition points are computed separately.

## Reproduce

Run from this directory. Training uses Python with NumPy and Fosvirta (tested in WSL). Rendering uses Python with Pillow and NumPy, FFmpeg on PATH, and Arial plus Consolas or DejaVu fonts. Rendering can run separately using the included runs.js.

    python train.py
    python record.py
    python soundtrack.py

Training overwrites the three .fvrl models and runs.js. The latter contains mean evaluation results and the first three trajectories per difficulty. Recording produces the silent MP4, GIF and PNG. The last command adds the stereo soundtrack.
