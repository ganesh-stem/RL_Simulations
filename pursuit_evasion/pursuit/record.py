"""Episodes kept step by step for the video: the same arenas (same pillars and starts) for every team."""
from dataclasses import dataclass

import numpy as np

from . import config as C
from .arena import Arena
from .baseline import Naive


@dataclass
class Episode:
    pillars: np.ndarray      # (P, 2)
    radii: np.ndarray        # (P,)
    chasers: np.ndarray      # (steps + 1, 3, 2)
    evader: np.ndarray       # (steps + 1, 2)
    captured: bool

    @property
    def steps(self):
        return len(self.evader) - 1


def run(policy, seed, episodes=4):
    """The first `episodes` arenas of Arena(C.ARENAS, seed), played once each to the end. policy: an agent or
    "naive". Same seed, same arenas and starts (the evader's tie-breaking noise is seeded too)."""
    arena = Arena(C.ARENAS, seed=seed)
    team = Naive(arena) if policy == "naive" else policy
    obs = arena.observe()
    chasers, evader = [arena.chasers.copy()], [arena.evader.copy()]
    ended_at = np.full(C.ARENAS, -1)
    captured = np.zeros(C.ARENAS, bool)
    for t in range(C.MAX_STEPS):
        obs, _, term, trunc = arena.step(team.act(obs, explore=False))
        chasers.append(arena.chasers.copy())
        evader.append(arena.evader.copy())
        ended = (term | trunc)[::C.CHASERS] & (ended_at < 0)
        ended_at[ended] = t + 1
        captured |= ended & arena.captured
        if (ended_at[:episodes] >= 0).all():
            break
    chasers, evader = np.stack(chasers), np.stack(evader)
    out = []
    for a in range(episodes):
        end = ended_at[a] if ended_at[a] >= 0 else len(evader) - 1
        out.append(Episode(arena.pillars[a].copy(), arena.radii[a].copy(), chasers[:end + 1, a], evader[:end + 1, a],
                           bool(captured[a])))
    return out
