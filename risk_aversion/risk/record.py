"""Many greedy episodes at once, kept step by step for the video: each walker starts again when its episode ends."""
from dataclasses import dataclass

import numpy as np

from . import config
from .cliff import WindyCliff


@dataclass
class Recording:
    label: str
    cells: np.ndarray        # (h, w) FLOOR / WALL / LAVA
    start: np.ndarray        # (x, y)
    goal: np.ndarray
    pos: np.ndarray          # (steps + 1, walkers, 2) cell of each walker
    gust: np.ndarray         # (steps + 1, walkers) pushed down by a gust on this step
    fell: np.ndarray         # (steps + 1, walkers) fell into the lava on this step
    reached: np.ndarray      # (steps + 1, walkers) reached the goal on this step
    restart: np.ndarray      # (steps + 1, walkers) starts a new episode at this step (drawn without a move)

    @property
    def steps(self):
        return len(self.pos) - 1


def run(agent, label, steps=360, seed=2024):
    """config.N_ENVS walkers for `steps` steps; every ended episode restarts at once from the start."""
    env = WindyCliff(config.N_ENVS, seed=seed)
    obs = env.reset()
    n = env.n
    pos, gust, fell, reached, restart = [env.pos.copy()], [], [], [], []
    zeros = np.zeros(n, bool)
    gust.append(zeros)
    fell.append(zeros)
    reached.append(zeros)
    restart.append(zeros)
    pending = zeros
    for _ in range(steps):
        obs, _, term, trunc = env.step(agent.act(obs, explore=False))
        ended = term | trunc
        pos.append(env.pos.copy())
        gust.append(env.last["gust"].copy())
        fell.append(env.last["fell"].copy())
        reached.append(env.last["reached"].copy())
        restart.append(pending)
        if ended.any():
            obs = env.reset(ended)
        pending = ended.copy()       # these walkers appear back at the start on the next step
    pos = np.stack(pos)
    restart = np.stack(restart)
    return Recording(label, env.cells.copy(), env.start.copy(), env.goal.copy(), pos, np.stack(gust),
                     np.stack(fell), np.stack(reached), restart)
