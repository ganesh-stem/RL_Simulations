# Control Lab

Open index.html locally to browse ten silent simulations. Each project includes a NumPy environment, a state feedback or scheduling rule, trained Fosvirta PPO, A2C and DQN checkpoints, per-trial test scores, a saved trajectory, an illustration and an MP4. All projects use the shared training and rendering code in this directory.

![Ten projects](gallery.png)

## Mean episode score

| Project | PPO | A2C | DQN | Rule | Replay |
|---|---:|---:|---:|---:|---|
| [Retro Burn](retro_burn/README.md) | 13.519 | 12.360 | 12.566 | 7.941 | [Video](retro_burn/simulation.mp4) |
| [Ridge Runner](ridge_runner/README.md) | 10.184 | 9.996 | 10.168 | 9.678 | [Video](ridge_runner/simulation.mp4) |
| [Balance Beam](balance_beam/README.md) | 105.347 | 88.300 | 104.248 | 66.725 | [Video](balance_beam/simulation.mp4) |
| [Ice Guard](ice_guard/README.md) | 34.471 | 27.713 | 34.701 | 20.135 | [Video](ice_guard/simulation.mp4) |
| [Reef Survey](reef_survey/README.md) | 120.261 | 115.475 | 120.029 | 107.234 | [Video](reef_survey/simulation.mp4) |
| [Sun Store](sun_store/README.md) | -53.612 | -111.379 | -53.794 | -53.765 | [Video](sun_store/simulation.mp4) |
| [Floodgate](floodgate/README.md) | 105.966 | 83.625 | 102.971 | 81.874 | [Video](floodgate/simulation.mp4) |
| [Sky Lift](sky_lift/README.md) | 28.074 | -80.155 | 28.163 | -9.147 | [Video](sky_lift/simulation.mp4) |
| [Orbit Link](orbit_link/README.md) | 31.324 | 28.504 | 31.319 | 23.271 | [Video](orbit_link/simulation.mp4) |
| [Fire Watch](fire_watch/README.md) | 77.280 | 71.951 | 77.413 | 78.078 | [Video](fire_watch/simulation.mp4) |

Higher scores are better within a row. Negative scores reflect costs. Scores have different units and rewards across tasks. A higher score does not necessarily mean a higher task completion rate.

## Protocol

Each project compares three Fosvirta algorithms with one hand-written rule. PPO uses a clipped policy update. A2C uses an actor and critic with shorter rollouts. DQN learns action values from replayed experience. Every method sees the same external random events for each test case.

The three agents share a training budget of 32 epochs each (48 for Retro Burn), 128 parallel 128-step episodes per epoch, two hidden layers of 48 units, seed 11 and a discount factor of 0.98. Rewards are scaled during training only. The models get equal interactions, not equal amounts of computation. The PPO checkpoints were reused from the initial experiments. Every four epochs, mean reward on validation seed 6001 selects the best checkpoint so far. Training batch seeds start at 100. All four controllers are tested without exploration on 256 new scenarios using seed 781234.

The replay shows the first trial. The small plots track cumulative score using shared axes. Individual project notes compare the top two sample means with 5,000 paired bootstrap resamples of test scenarios. The intervals are descriptive, with no correction for choosing the top pair after testing.

These are small educational models with one training seed and simple baselines. Close differences can be noise. They are unsuitable for operational decisions. The physics and time scales are simplified. Video playback uses eight decisions per second.

## Running locally

From this directory use Python with NumPy and [Fosvirta](https://pypi.org/project/fosvirta/) for training and verification. Tested in Linux under WSL. Use Pillow, NumPy, FFmpeg on PATH and Arial or DejaVu Sans to render locally. Training overwrites checkpoints and scores. Rendering uses saved states without requiring Fosvirta.

    python lab.py ridge_runner balance_beam ice_guard reef_survey sun_store floodgate sky_lift orbit_link fire_watch
    python lab.py retro_burn --epochs 48
    python verify.py
    python render.py
    python catalog.py

Use the commands inside a project README to train and render just that project. Keep the other project folders alongside it for gallery generation. The verifier reloads all 30 policies and checks all 10,240 scores and the first trial for each controller.
