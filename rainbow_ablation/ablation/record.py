"""Running a trained agent on one map and keeping every step, for testing and replays."""
from dataclasses import dataclass

import numpy as np
import fosvirta as fv

from . import config, theme
from .envs import make_env

DRAWN_RAYS = 90             # finer than the robots' own 16 rays, so the visible area draws as a smooth shape


@dataclass
class Recording:
    label: str
    cells: np.ndarray        # (height, width) map, nonzero = wall
    poses: np.ndarray        # (steps + 1, robots, 3): x, y, heading
    goals: np.ndarray        # (robots, 2)
    states: np.ndarray       # (steps + 1, robots): theme.RUNNING / REACHED / CRASHED / TIMED_OUT
    rays: np.ndarray         # (steps + 1, robots, DRAWN_RAYS): what each robot can see, for drawing

    @property
    def steps(self):
        return len(self.poses) - 1

    def outcome(self):
        final = self.states[-1]
        return {name: int(np.sum(final == s)) for s, name in theme.STATE_TEXT.items()}


def run(agent, map_type, map_seed, label="", reset_seed=0, max_steps=400):
    """Greedy episodes of config.N_ENVS robots on one shared map of `map_type`; returns a Recording."""
    env = make_env(map_type, map_seed=map_seed, shared_map=True)
    obs = env.reset([reset_seed * 1000 + i for i in range(config.N_ENVS)])
    grid = env.map(0)
    angles = np.linspace(-np.pi, np.pi, DRAWN_RAYS, endpoint=False).astype(np.float32)

    def snapshot():
        p = np.asarray(env.poses, np.float32).copy()
        return p, fv.sim.raycast(grid, p, angles, max_range=config.ENV["max_range"])

    p, r = snapshot()
    n = config.N_ENVS
    poses, rays, states = [p], [r], [np.zeros(n, np.int8)]
    state = np.zeros(n, np.int8)
    for _ in range(max_steps):
        obs, reward, term, trunc = env.step(agent.act(obs, explore=False))
        term, trunc, reward = np.asarray(term, bool), np.asarray(trunc, bool), np.asarray(reward)
        p, r = snapshot()
        running = state == theme.RUNNING
        state = state.copy()
        # an episode ends at the goal (reward +10) or in a crash (-5): the reward's sign tells them apart
        state[running & term & (reward > 0)] = theme.REACHED
        state[running & term & (reward <= 0)] = theme.CRASHED
        state[running & trunc & ~term] = theme.TIMED_OUT
        p[~running] = poses[-1][~running]          # robots that finished stay where they ended
        poses.append(p)
        rays.append(r)
        states.append(state)
        if not (state == theme.RUNNING).any():
            break
    return Recording(label, np.asarray(grid.cells), np.stack(poses), np.asarray(env.goals, np.float32),
                     np.stack(states), np.stack(rays))
