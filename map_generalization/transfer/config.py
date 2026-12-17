"""What is compared: which map types an agent trains on, and how it is tested on every type."""

# The four kinds of world fosvirta's GridNavigation can generate (besides an empty "open" field).
MAP_TYPES = ["obstacles", "rooms", "caves", "maze"]
MAP_TITLES = {"obstacles": "Obstacles", "rooms": "Rooms", "caves": "Caves", "maze": "Maze"}

# Five agents: one specialist per map type, and one generalist that trains on all four in turn.
TRAINING_SETS = {
    "Obstacles": ["obstacles"],
    "Rooms": ["rooms"],
    "Caves": ["caves"],
    "Maze": ["maze"],
    "All four": MAP_TYPES,
}

ALGORITHM = "ppo"              # the strongest per second of training in maze_robots
STEPS = 6_000_000              # per agent: about 150 seconds on a laptop (i5-1240P)
ROTATE_EVERY = 200_000         # the generalist switches map type this often
CHECKPOINTS = 6
SEEDS = (0, 1, 2)

# The task of maze_robots (16 LiDAR rays, a goal at least 8 cells away), with a smaller robot.
ENV = dict(size=40, rays=16, max_range=8.0, path_progress=True,
           radius=0.3)            # smaller than the default 0.5: the doors of "rooms" maps are one cell wide
N_ENVS = 16
TRAIN_MAP_SEED = 7             # training maps (a new one every episode); test maps use other seeds: unseen
TEST_MAP_SEEDS = (101, 102, 103, 104)
VIDEO_MAP_SEED = 2024           # the maps of the GIF and of the per-agent videos
VIDEO_MAP_SEEDS = (2024, 2025, 2026)   # the three sets of maps of the side-by-side video

# chart colour per training set (map-type specialists, then the generalist)
COLORS = {"Obstacles": "#4cc9f0", "Rooms": "#c77dff", "Caves": "#ffd166", "Maze": "#06d6a0", "All four": "#ff6b6b"}
