"""One episode of one intersection, kept step by step for the video. Every controller gets the same traffic: the
arrivals come from the intersection's own random generator, used the same way whatever the lights do."""
from dataclasses import dataclass

import numpy as np

from . import config as C
from .evaluate import HAND_WRITTEN
from .intersection import Intersection


@dataclass
class Frame:
    cars: np.ndarray
    moved: np.ndarray
    wait: np.ndarray
    spill: np.ndarray
    phase: int
    yellow: bool
    t: int
    pattern: str
    waiting: int
    mean_wait: float


def run(policy, seed, steps=C.EPISODE_STEPS):
    """Frames of environment 0 of Intersection(C.N_ENVS, seed) under `policy` (an agent or a HAND_WRITTEN name).
    (A trained agent acts on exactly C.N_ENVS intersections, so all of them run and the first is kept.)"""
    j = Intersection(C.N_ENVS, seed=seed)
    ctl = HAND_WRITTEN[policy](j) if isinstance(policy, str) else policy
    names = list(C.PATTERNS)
    obs = j.observe()
    frames = [_frame(j, names)]
    for _ in range(steps):
        obs, _, _, _ = j.step(ctl.act(obs, explore=False))
        frames.append(_frame(j, names))
    return frames


def _frame(j, names):
    period = min(int(j.t[0]) // C.PERIOD, 2)
    stopped = int((j.cars[0] & ~j.moved[0]).sum() + j.spill[0].sum())
    return Frame(j.cars[0].copy(), j.moved[0].copy(), j.wait[0].copy(), j.spill[0].copy(), int(j.phase[0]),
                 bool(j.yellow[0] > 0), int(j.t[0]), names[j.periods[0, period]], stopped,
                 float(j.mean_wait()[0]))
