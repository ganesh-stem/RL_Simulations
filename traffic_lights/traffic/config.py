"""The intersection, the traffic, the rules of the lights, and the training budget."""

LANE_CELLS = 30                # cells of road before the stop line (one car per cell); one cell is one car length
DT = 1.0                       # seconds per step; a moving car advances one cell per step
EPISODE_STEPS = 600            # 10 minutes
MIN_GREEN = 5                  # a light stays green at least this long
YELLOW = 3                     # all-red clearance between phases

# Lanes: 0 northbound (from the south), 1 southbound, 2 eastbound (from the west), 3 westbound.
# Phase 0 gives green to lanes 0 and 1 (north-south), phase 1 to lanes 2 and 3 (east-west).
LANES = 4
PHASE_LANES = ((0, 1), (2, 3))

# Demand: arrivals per second on each lane. Every episode strings together three 200-second periods, each drawn
# from these patterns, so the busy direction changes during the episode.
PATTERNS = {
    "north-south rush": (0.36, 0.36, 0.08, 0.08),
    "east-west rush": (0.08, 0.08, 0.36, 0.36),
    "balanced": (0.2, 0.2, 0.2, 0.2),
    "one heavy lane": (0.45, 0.1, 0.12, 0.12),
}
PERIOD = 200
DEMAND_JITTER = 0.15           # each period's rates are scaled by a random factor in [1 - j, 1 + j]

# reward: minus the number of waiting cars (stopped this step), scaled
REWARD_SCALE = 1 / 20

# The hand-written controllers, each tuned on its own traffic (seeds not used for testing):
#   fixed timer, green each way:  8 s 16.8, 10 s 14.8, 12 s 13.9, 15 s 13.5, 20 s 14.0, 30 s 16.5, 40 s 19.1
#   queue rule, margin:           0 15.5, 1 11.8, 2 8.8, 3 7.1, 4 6.4, 6 6.2, 8 7.0   (seconds of waiting per car)
FIXED_GREEN = 15               # the fixed timer: 15 s each way (its best)
QUEUE_MARGIN = 6               # the queue rule switches when the red side has 6 more cars stopped (its best)

N_ENVS = 32
STEPS = 3_000_000
SEEDS = (0, 1, 2)
PPO = dict(n_steps=256, epochs=4, minibatch_size=1024, ent_coef=0.01, lr=3e-4, gamma=0.98, hidden=[64, 64])
TEST_EPISODES = 96
