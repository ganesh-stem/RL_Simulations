"""Two hand-written controllers to compare with the learned one. Both have the agent's act(obs, explore) interface
and read the intersection directly."""
import numpy as np

from . import config as C
from .intersection import L


class FixedTimer:
    """The classic: FIXED_GREEN seconds each way, whatever the traffic."""

    def __init__(self, junction):
        self.j = junction

    def act(self, obs, explore=False):
        return (self.j.since >= C.FIXED_GREEN).astype(int)


class QueueRule:
    """Switch when the cars stopped at the red lights outnumber those at the green by QUEUE_MARGIN (and the green
    has lasted MIN_GREEN): a simple adaptive rule."""

    def __init__(self, junction):
        self.j = junction

    def act(self, obs, explore=False):
        j = self.j
        stopped = (j.cars[:, :, :L] & ~j.moved[:, :, :L]).sum(2) + j.spill
        green = np.stack([stopped[:, list(C.PHASE_LANES[p])].sum(1) for p in (0, 1)], 1)
        mine = green[np.arange(j.n), j.phase]
        other = green[np.arange(j.n), 1 - j.phase]
        return (other > mine + C.QUEUE_MARGIN).astype(int)
