"""Running a trained agent and keeping every step, for evaluation and replays."""
from dataclasses import dataclass

import numpy as np
import fosvirta as fv

from . import config, theme
from .envs import make_env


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

    def steps_to_goal(self):
        """For each robot that reached its goal, the step it arrived."""
        arrived = (self.states == theme.REACHED).argmax(0)
        return arrived[self.states[-1] == theme.REACHED]


DRAWN_RAYS = 90             # finer than the robots' own 16 rays, so the visible area draws as a smooth shape


def ray_angles(n=DRAWN_RAYS):
    return np.linspace(-np.pi, np.pi, n, endpoint=False).astype(np.float32)


def run(agent, algorithm, robots, map_seed, reset_seed=0, max_steps=400):
    """Greedy episodes of `robots` robots in one shared maze; returns a Recording. `robots` must be the number of
    environments the agent was built for (config.N_ENVS)."""
    env = make_env(algorithm, n_envs=robots, map_seed=map_seed, shared_map=True)
    obs = env.reset([reset_seed * 1000 + i for i in range(robots)])
    grid = env.map(0)
    angles = ray_angles()
    goal_radius = 1.0 + 0.5                    # goal radius plus the robot's own radius

    def snapshot():
        p = np.asarray(env.poses, np.float32).copy()
        return p, fv.sim.raycast(grid, p, angles, max_range=config.ENV["max_range"])

    p, r = snapshot()
    poses, rays, states = [p], [r], [np.zeros(robots, np.int8)]
    state = np.zeros(robots, np.int8)
    for _ in range(max_steps):
        obs, _, term, trunc = env.step(agent.act(obs, explore=False))
        term, trunc = np.asarray(term, bool), np.asarray(trunc, bool)
        p, r = snapshot()
        running = state == theme.RUNNING
        dist = np.linalg.norm(p[:, :2] - np.asarray(env.goals), axis=1)
        state = state.copy()
        state[running & term & (dist <= goal_radius)] = theme.REACHED
        state[running & term & (dist > goal_radius)] = theme.CRASHED
        state[running & trunc & ~term] = theme.TIMED_OUT
        p[~running] = poses[-1][~running]          # robots that finished stay where they ended
        poses.append(p)
        rays.append(r)
        states.append(state)
        if not (state == theme.RUNNING).any():
            break
    return Recording(algorithm.label, np.asarray(grid.cells), np.stack(poses), np.asarray(env.goals, np.float32),
                     np.stack(states), np.stack(rays))
