"""The arena, the speeds, the rewards and the training budget."""

SIZE = 20.0                    # the arena is SIZE x SIZE
PILLARS = 5                    # round obstacles, placed anew every episode
PILLAR_RADIUS = (0.8, 1.6)
DT = 0.1                       # seconds per step
CHASERS = 3
CHASER_SPEED = 4.0             # units per second
EVADER_SPEED = 4.8             # 20% faster than any chaser: one chaser alone can never catch it
CAPTURE_RADIUS = 0.7
BODY_RADIUS = 0.3
MAX_STEPS = 300                # 30 seconds

# The evader looks ahead in 16 directions and runs toward the point farthest from every chaser, keeping away from
# walls and pillars.
EVADER_DIRECTIONS = 16
EVADER_LOOKAHEAD = 4           # steps

# Rewards, shared by the team: +10 when any chaser catches the evader, -0.01 per step, plus a small reward for
# each chaser's own progress toward the evader.
CAPTURE_REWARD = 10.0
STEP_COST = 0.01
PROGRESS_REWARD = 0.05         # per unit of distance closed

ACTIONS = 8                    # move in one of 8 directions

ARENAS = 32                    # arenas trained in parallel (x 3 chasers = 96 agent rows)
STEPS = 4_000_000              # chaser-steps of PPO (the team learns within about 1M)
SEEDS = (0, 1, 2)
PPO = dict(n_steps=128, epochs=4, minibatch_size=1024, ent_coef=0.01, lr=3e-4, hidden=[128, 128])
TEST_EPISODES = 256
