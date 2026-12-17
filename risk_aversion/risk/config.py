"""The windy cliff: its layout, the gusts, the rewards, and the agents compared."""
from dataclasses import dataclass, field

# Layout, bottom row first (y = 0 at the bottom). S start, G goal, L lava, # wall, . floor.
#   The edge route runs along row 1, next to the lava: 13 steps.
#   The safe route climbs over the wall to row 4 and back down: 19 steps.
LAYOUT = [
    "#LLLLLLLLLLLL#",
    "S............G",
    "..##########..",
    "..##########..",
    "..............",
    "..............",
]
WIDTH, HEIGHT = len(LAYOUT[0]), len(LAYOUT)

GUST = 0.03                    # chance per step that a gust pushes the agent one cell down
STEP_COST = 1.0                # reward -1 per step
LAVA_PENALTY = 20.0            # falling in the lava: -20 more, and the episode ends
MAX_STEPS = 60

# Measured with scripted policies (4,096 episodes each): the edge is better on average (-17.1 against -19.1),
# although 31% of edge runs end in the lava; but the mean of its worst half of outcomes is worse (-21.2 against
# -19.3), and of its worst quarter much worse (-27.4 against -19.6). Jumping into the lava at once (-22.0) is worse
# than the safe route under every measure.


@dataclass(frozen=True)
class AgentSpec:
    label: str
    algorithm: str
    note: str
    options: dict = field(default_factory=dict)


AGENTS = [
    AgentSpec("DQN", "dqn", "maximizes the average return"),
    AgentSpec("QR-DQN", "qr_dqn", "learns the spread of returns, still maximizes the average"),
    AgentSpec("QR-DQN, CVaR 50%", "qr_dqn", "maximizes the average of the worst half of outcomes", dict(cvar=0.5)),
    AgentSpec("QR-DQN, CVaR 25%", "qr_dqn", "maximizes the average of the worst quarter of outcomes",
              dict(cvar=0.25)),
]
# train_every counts act/observe calls (each carries N_ENVS steps) and target_update_interval counts gradient
# steps, so: 4 updates per call, and a target-network copy every 500 updates. (With 2, QR-DQN needed about
# 500k steps to find the best route; with 4, about 250k.)
COMMON = dict(learning_starts=2_000, buffer_size=100_000, eps_decay_steps=150_000, eps_end=0.05, train_every=1,
              gradient_steps=4, target_update_interval=500, lr=5e-4, hidden=[64, 64])

N_ENVS = 32
STEPS = 600_000
SEEDS = (0, 1, 2, 3, 4)
TEST_EPISODES = 2_000

COLORS = {"DQN": "#4cc9f0", "QR-DQN": "#06d6a0", "QR-DQN, CVaR 50%": "#ffd166", "QR-DQN, CVaR 25%": "#c77dff"}
