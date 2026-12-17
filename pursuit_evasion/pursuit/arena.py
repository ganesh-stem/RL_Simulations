"""Batched pursuit-evasion: `arenas` independent arenas, each with CHASERS chasers and one evader.

Agent rows are arena-major: row a * CHASERS + i is chaser i of arena a. Ended arenas are NOT reset by step: call
reset(mask) with a per-arena mask."""
import numpy as np

from . import config as C
from .evader import evader_direction

ANGLES = np.linspace(0, 2 * np.pi, C.ACTIONS, endpoint=False)
DIRECTIONS = np.c_[np.cos(ANGLES), np.sin(ANGLES)]
OBS = 16


class Arena:
    def __init__(self, arenas, seed=0):
        self.n = arenas
        self.rng = np.random.default_rng(seed)
        self.pillars = np.zeros((arenas, C.PILLARS, 2))
        self.radii = np.zeros((arenas, C.PILLARS))
        self.chasers = np.zeros((arenas, C.CHASERS, 2))
        self.evader = np.zeros((arenas, 2))
        self.evader_vel = np.zeros((arenas, 2))
        self.t = np.zeros(arenas, int)
        self.captured = np.zeros(arenas, bool)
        self.reset()

    # ---------- setup ----------
    def _free_points(self, a, k, margin):
        """k random points in arena a, clear of its pillars and walls by `margin`."""
        pts = []
        while len(pts) < k:
            p = self.rng.uniform(margin, C.SIZE - margin, 2)
            if np.all(np.linalg.norm(self.pillars[a] - p, axis=1) > self.radii[a] + margin):
                pts.append(p)
        return np.array(pts)

    def reset(self, mask=None):
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        for a in np.flatnonzero(mask):
            self.radii[a] = self.rng.uniform(*C.PILLAR_RADIUS, C.PILLARS)
            self.pillars[a] = self.rng.uniform(4, C.SIZE - 4, (C.PILLARS, 2))
            # the evader starts near the middle, the chasers together in a random corner
            self.evader[a] = self._free_points(a, 1, 1.0)[0] * 0.4 + C.SIZE * 0.3
            corner = self.rng.integers(0, 2, 2) * (C.SIZE - 4) + 2
            for i in range(C.CHASERS):
                for _ in range(100):
                    p = corner + self.rng.uniform(-1.5, 1.5, 2)
                    if np.all(np.linalg.norm(self.pillars[a] - p, axis=1) > self.radii[a] + 0.5):
                        break
                self.chasers[a, i] = np.clip(p, 0.5, C.SIZE - 0.5)
        self.evader = self._push_out(self.evader[:, None], C.BODY_RADIUS)[:, 0]
        self.evader_vel[mask] = 0
        self.t[mask] = 0
        self.captured[mask] = False
        return self.observe()

    # ---------- physics ----------
    def _push_out(self, pos, r):
        """Keep bodies of radius r inside the walls and outside the pillars. pos: (n, k, 2)."""
        pos = np.clip(pos, r, C.SIZE - r)
        d = pos[:, :, None, :] - self.pillars[:, None, :, :]                 # (n, k, P, 2)
        dist = np.linalg.norm(d, axis=-1) + 1e-9
        inside = dist < (self.radii[:, None, :] + r)
        push = (self.radii[:, None, :] + r - dist) * inside
        pos = pos + (d / dist[..., None] * push[..., None]).sum(2)
        return np.clip(pos, r, C.SIZE - r)

    def step(self, actions):
        """actions: one per agent row. Returns obs, reward (per row), terminated (per row), truncated (per row)."""
        act = np.asarray(actions, int).reshape(self.n, C.CHASERS)
        before = np.linalg.norm(self.chasers - self.evader[:, None], axis=-1)
        self.chasers = self._push_out(self.chasers + DIRECTIONS[act] * C.CHASER_SPEED * C.DT, C.BODY_RADIUS)
        d = evader_direction(self)
        new_e = self._push_out((self.evader + d * C.EVADER_SPEED * C.DT)[:, None], C.BODY_RADIUS)[:, 0]
        self.evader_vel = (new_e - self.evader) / C.DT
        self.evader = new_e
        self.t += 1
        after = np.linalg.norm(self.chasers - self.evader[:, None], axis=-1)
        self.captured = after.min(1) < C.CAPTURE_RADIUS
        truncated = ~self.captured & (self.t >= C.MAX_STEPS)
        reward = (C.PROGRESS_REWARD * (before - after) - C.STEP_COST
                  + C.CAPTURE_REWARD * self.captured[:, None])
        rows = lambda v: np.repeat(v, C.CHASERS)                             # noqa: E731
        return self.observe(), reward.reshape(-1).astype(np.float32), rows(self.captured), rows(truncated)

    # ---------- observations ----------
    def observe(self):
        """Per chaser: evader position relative to it and the evader's velocity, its own position, its two
        teammates relative to it, the nearest pillar relative to it and that pillar's radius, the evader's
        position in the arena, and the time used. Distances in arena sizes."""
        L = C.SIZE
        own = self.chasers                                                    # (n, 3, 2)
        rel_e = (self.evader[:, None] - own) / L
        vel = np.repeat((self.evader_vel / C.EVADER_SPEED)[:, None], C.CHASERS, 1)
        mates = np.stack([np.roll(own, -k, axis=1) - own for k in (1, 2)], 2).reshape(self.n, C.CHASERS, 4) / L
        d = self.pillars[:, None] - own[:, :, None]                          # (n, 3, P, 2)
        gap = np.linalg.norm(d, axis=-1) - self.radii[:, None]
        k = gap.argmin(-1)
        near = np.take_along_axis(d, k[..., None, None].repeat(2, -1), 2)[:, :, 0] / L
        rad = np.take_along_axis(np.broadcast_to(self.radii[:, None], gap.shape), k[..., None], 2) / L
        e_abs = np.repeat((self.evader / L)[:, None], C.CHASERS, 1)
        time = np.repeat((self.t / C.MAX_STEPS)[:, None, None], C.CHASERS, 1)
        obs = np.concatenate([rel_e, vel, own / L, mates, near, rad, e_abs, time], -1)
        return obs.reshape(self.n * C.CHASERS, OBS).astype(np.float32)
