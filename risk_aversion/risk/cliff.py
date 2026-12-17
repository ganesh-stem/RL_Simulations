"""The windy cliff as a batched environment: n_envs agents, each in its own copy of the grid, stepped together."""
import numpy as np

from . import config

FLOOR, WALL, LAVA = 0, 1, 2
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
MOVES = np.array([[0, 1], [0, -1], [-1, 0], [1, 0]])
EDGE_ROW = 1                   # the row next to the lava


def parse(layout=config.LAYOUT):
    """(cells[y, x], start (x, y), goal (x, y)) from the text layout (bottom row first)."""
    h, w = len(layout), len(layout[0])
    cells = np.zeros((h, w), np.int8)
    for y, row in enumerate(layout):
        for x, ch in enumerate(row):
            if ch == "#":
                cells[y, x] = WALL
            elif ch == "L":
                cells[y, x] = LAVA
            elif ch == "S":
                start = (x, y)
            elif ch == "G":
                goal = (x, y)
    return cells, np.array(start), np.array(goal)


class WindyCliff:
    """reset() -> obs; step(actions) -> obs, reward, terminated, truncated. Observations are one-hot positions.
    Ended episodes are NOT reset by step: call reset(mask) for them. `last` holds what happened on the last step
    (gust, fell, reached) for drawing and statistics."""

    def __init__(self, n_envs, seed=0):
        self.n = n_envs
        self.cells, self.start, self.goal = parse()
        self.h, self.w = self.cells.shape
        self.observation_size = self.h * self.w
        self.rng = np.random.default_rng(seed)
        self.pos = np.tile(self.start, (n_envs, 1))
        self.t = np.zeros(n_envs, int)
        self.last = {}

    def obs(self):
        o = np.zeros((self.n, self.observation_size), np.float32)
        o[np.arange(self.n), self.pos[:, 1] * self.w + self.pos[:, 0]] = 1.0
        return o

    def reset(self, mask=None):
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        self.pos[mask] = self.start
        self.t[mask] = 0
        return self.obs()

    def _blocked(self, p):
        out = (p[:, 0] < 0) | (p[:, 0] >= self.w) | (p[:, 1] < 0) | (p[:, 1] >= self.h)
        q = np.clip(p, 0, [self.w - 1, self.h - 1])
        return out | (self.cells[q[:, 1], q[:, 0]] == WALL)

    def step(self, actions):
        a = np.asarray(actions, int).reshape(-1)
        nxt = self.pos + MOVES[a]
        self.pos = np.where(self._blocked(nxt)[:, None], self.pos, nxt)
        # the wind: sometimes a gust pushes the agent one cell down (into the lava, if it is next to it)
        gust = self.rng.random(self.n) < config.GUST
        pushed = self.pos + MOVES[DOWN]
        moved = gust & ~self._blocked(pushed) & ~np.all(self.pos == self.goal, axis=1)
        self.pos = np.where(moved[:, None], pushed, self.pos)
        self.t += 1
        fell = self.cells[self.pos[:, 1], self.pos[:, 0]] == LAVA
        reached = np.all(self.pos == self.goal, axis=1)
        reward = -config.STEP_COST - config.LAVA_PENALTY * fell
        terminated = fell | reached
        truncated = ~terminated & (self.t >= config.MAX_STEPS)
        self.last = {"gust": moved, "fell": fell, "reached": reached}
        return self.obs(), reward.astype(np.float32), terminated, truncated
