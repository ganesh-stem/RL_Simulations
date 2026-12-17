"""The naive team for comparison: every chaser runs straight at the evader."""
from .arena import DIRECTIONS


def naive_actions(arena):
    """For each agent row, the one of the 8 moves closest to the direction of the evader."""
    to_e = arena.evader[:, None] - arena.chasers                              # (n, 3, 2)
    return (to_e @ DIRECTIONS.T).argmax(-1).reshape(-1)


class Naive:
    """An object with the agent's act(obs, explore) interface, reading the arena directly."""

    def __init__(self, arena):
        self.arena = arena

    def act(self, obs, explore=False):
        return naive_actions(self.arena)

