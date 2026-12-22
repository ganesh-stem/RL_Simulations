# Tidal Run

[Watch three crossings and the full results in a silent video](media/crossings.mp4)

![Twin-thruster boats steering toward a buoy](media/preview.gif)

Can a boat compensate for a current it cannot measure directly? This experiment uses [Fosvirta](https://pypi.org/project/fosvirta/) for both the BoatInWaves environment and the learning algorithms.

## Results

| Pilot | Buoys reached | Mean time |
|---|---:|---:|
| Bearing controller | 163 of 256 | 21.69 s |
| PPO | 150 of 256 | 21.95 s |
| Recurrent PPO | 141 of 256 | 21.95 s |
| Same recurrent policy with memory cleared each step | 129 of 256 | 22.92 s |

The bearing controller steers toward the buoy and adds forward thrust when facing it. This simple rule won on reach count. Keeping the recurrent policy's memory intact produced 12 more arrivals than clearing its state every step. This comparison tests one trained policy. It does not prove that the policy inferred the current or that one algorithm generally wins.

Every pilot faces the same 256 seeds (50000 through 50255). All start at the origin. The target is 20 to 36 m away. Arrival requires getting within 2 m. Each missed target counts as 25.6 seconds. The video shows the first three seeds in order. All three visible pilots succeeded on those examples. The final table includes failures across the full set.

## Simulation and learning

The boat has two continuous thrust commands. Wind varies from 5 to 14 m/s and the current can reach 0.85 m/s. The current observation is zeroed. The remaining observations include the goal relative to the boat, motion, wind, wave slope and previous action. The current shown in the video is for viewers only.

The simulator models surge, sway and yaw with wind, drag, wave slopes and Stokes drift. It does not model roll, pitch or heave. The video reconstructs waves from the recorded sea components and softens short ripples for display. The saved wave components are checked against the simulator in verify.py. Water color, vessel icons and foam trails are illustrative. The bearing baseline follows the steering rule in the library's boat example.

PPO and continuous RecurrentPpo each use 80 batches of 48 simultaneous crossings with 128 control ticks per batch, including absorbing terminal states. One tick is 0.2 simulated seconds. Both train with seed 17 and the same episode seeds starting at 1000. The final policies are tested without exploration. Validation runs every ten batches on 64 separate seeds starting at 9000.

## Reproduce

Training and verification use NumPy and a Fosvirta build exposing BoatInWaves and RecurrentPpo, tested with the Linux wheel in WSL. Run from this folder.

    python experiment.py
    python verify.py

The experiment writes validation.json, results.json, replay.json and the feed-forward checkpoint ppo.fvrl. The recurrent API used here has no save method. Rerun training to regenerate that policy. The saved trajectories suffice for playback. Verification checks hidden current observations, paired initial conditions, goal contacts, wave elevation samples and result counts.

Rendering uses NumPy, Pillow, FFmpeg on PATH and Arial or DejaVu Sans. It needs no trained model or Fosvirta installation.

    python record.py
