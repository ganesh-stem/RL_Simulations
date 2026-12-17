"""The variants: plain DQN, then Rainbow's pieces added one at a time, all with the same number of steps."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Variant:
    label: str                 # name in charts and videos
    added: str                 # what this step adds, in plain words
    options: dict = field(default_factory=dict)


# Each variant keeps everything before it and adds one piece. The last one is fosvirta's "rainbow".
VARIANTS = [
    Variant("DQN", "plain deep Q-learning", {}),
    Variant("+ Double", "double Q-learning: less over-optimistic values", dict(double_q=True)),
    Variant("+ Dueling", "dueling network: state value and action advantages apart",
            dict(double_q=True, dueling=True)),
    Variant("+ Prioritized", "prioritized replay: replay surprising experience more",
            dict(double_q=True, dueling=True, prioritized=True)),
    Variant("+ 3-step", "3-step returns: rewards propagate faster",
            dict(double_q=True, dueling=True, prioritized=True, n_step=3)),
    Variant("+ Distributional", "distributional values (C51): the whole spread of returns = Rainbow",
            dict(double_q=True, dueling=True, prioritized=True, n_step=3, distribution="categorical")),
]

ALGORITHM = "dqn"
STEPS = 2_300_000              # the budget Rainbow had in maze_robots; every variant gets the same
CHECKPOINTS = 8
SEEDS = (0, 1, 2)

# The task of maze_robots: 16 robots with 16 LiDAR rays in generated mazes, goals at least 8 cells away.
ENV = dict(map="maze", size=40, rays=16, max_range=8.0, path_progress=True, radius=0.5)
N_ENVS = 16
TRAIN_MAP_SEED = 7
TEST_MAP_SEEDS = (101, 102, 103, 104)
VIDEO_MAP_SEEDS = (2024, 2025, 2026)

# one hue stepping from dim to bright: each variant is the previous one plus a piece
COLORS = ["#4a6fa5", "#5b86c4", "#6c9ee0", "#8a7ff0", "#b07cf0", "#c77dff"]
