"""What is compared: the algorithms, how long each trains, and the maze task."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Algorithm:
    label: str                 # name shown in charts and animations
    name: str                  # fosvirta.rl algorithm name
    continuous: bool           # continuous (turn, speed) actions, else 5 discrete moves
    steps: int                 # environment steps of training
    options: dict = field(default_factory=dict)


# One from each family. Every algorithm gets the same training time, about 150 seconds per run on a laptop
# (i5-1240P): the budgets come from measured speeds, which differ about 80x (SAC ~2,000 steps/s, A2C ~155,000).
ALGORITHMS = [
    Algorithm("DQN", "dqn", False, 15_000_000),
    Algorithm("Rainbow", "rainbow", False, 2_300_000),
    Algorithm("PPO", "ppo", False, 6_000_000),
    Algorithm("A2C", "a2c", False, 23_000_000),
    Algorithm("SAC", "sac", True, 300_000),
]

# The task: robots with 16 LiDAR rays on generated mazes (size=40, 37 x 37 cells) must reach a goal at least 8 cells away.
ENV = dict(
    map="maze",
    size=40,
    rays=16,
    max_range=8.0,
    path_progress=True,        # reward progress along the shortest path, not straight-line distance
)
N_ENVS = 16                    # robots trained in parallel
TRAIN_MAP_SEED = 7             # training maps; evaluation uses other seeds, so its mazes are unseen
EVAL_MAP_SEEDS = (101, 102, 103, 104)
REPLAY_MAP_SEED = 2024         # the maze shown in the GIFs
VIDEO_MAP_SEEDS = (2024, 2025, 2026)   # the mazes shown, one after another, in the MP4 videos
SEEDS = (0, 1, 2)              # training seeds per algorithm


def by_label(label):
    for a in ALGORITHMS:
        if a.label.lower() == label.lower():
            return a
    raise KeyError(f"unknown algorithm {label!r}: choose from {', '.join(a.label for a in ALGORITHMS)}")
