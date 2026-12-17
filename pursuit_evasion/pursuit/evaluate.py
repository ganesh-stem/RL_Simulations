"""How often and how fast a team catches the evader, over many episodes."""
import numpy as np

from . import config as C
from .arena import Arena
from .baseline import Naive


def run_episodes(policy, episodes=C.TEST_EPISODES, seed=777):
    """Greedy episodes, C.ARENAS at a time. policy: a trained agent, or "naive". Returns per-episode arrays
    `captured` and `steps`."""
    arena = Arena(C.ARENAS, seed=seed)
    team = Naive(arena) if policy == "naive" else policy
    obs = arena.reset()
    captured, steps = [], []
    while len(captured) < episodes:
        obs, _, term, trunc = arena.step(team.act(obs, explore=False))
        ended = (term | trunc)[::C.CHASERS]
        for a in np.flatnonzero(ended):
            captured.append(bool(arena.captured[a]))
            steps.append(int(arena.t[a]))
        if ended.any():
            obs = arena.reset(ended)
    return np.array(captured[:episodes]), np.array(steps[:episodes])


def test(policy, episodes=C.TEST_EPISODES, seed=777):
    captured, steps = run_episodes(policy, episodes, seed)
    return {
        "captured": float(captured.mean()),
        "seconds_to_capture": float(steps[captured].mean() * C.DT) if captured.any() else None,
        "episodes": int(len(captured)),
    }
