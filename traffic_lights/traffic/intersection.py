"""A batched four-way intersection: n independent copies, each with four one-lane approaches and a two-phase light.

Each lane is a line of cells: LANE_CELLS before the stop line, 2 cells across the junction, LANE_CELLS beyond it.
A car moves one cell per step when the cell ahead is free; at the stop line it waits unless its light is green.
Cars that arrive while the first cell is taken wait off-screen (the spill-back queue) and count as waiting.

Actions: 0 keep the current phase, 1 switch (ignored before MIN_GREEN, and during the yellow). Ended episodes are
NOT reset by step: call reset(mask)."""
import numpy as np

from . import config as C

L = C.LANE_CELLS
CELLS = 2 * L + 2              # cells along one lane
STOP = L - 1                   # the last cell before the junction
OBS = 4 * C.LANES + 4


class Intersection:
    def __init__(self, n, seed=0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.cars = np.zeros((n, C.LANES, CELLS), bool)
        self.wait = np.zeros((n, C.LANES, CELLS), np.int32)    # seconds each car has been stopped (for drawing)
        self.spill = np.zeros((n, C.LANES), np.int32)
        self.phase = np.zeros(n, np.int32)
        self.yellow = np.zeros(n, np.int32)                   # steps of all-red left
        self.since = np.zeros(n, np.int32)                    # steps since the phase turned green
        self.t = np.zeros(n, np.int32)
        self.rates = np.zeros((n, 3, C.LANES))
        self.periods = np.zeros((n, 3), np.int32)
        # statistics of the current episode
        self.waited = np.zeros(n)                             # car-seconds spent waiting
        self.passed = np.zeros(n)                             # cars through the junction
        self.moved = np.zeros((n, C.LANES, CELLS), bool)      # which cars moved on the last step (for drawing)
        self.reset()

    def reset(self, mask=None):
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        names = list(C.PATTERNS)
        for e in np.flatnonzero(mask):
            self.periods[e] = self.rng.integers(0, len(names), 3)
            scale = self.rng.uniform(1 - C.DEMAND_JITTER, 1 + C.DEMAND_JITTER, (3, 1))
            self.rates[e] = np.array([C.PATTERNS[names[k]] for k in self.periods[e]]) * scale
        for a in (self.cars, self.wait, self.moved):
            a[mask] = 0
        for a in (self.spill, self.yellow, self.since, self.t, self.waited, self.passed):
            a[mask] = 0
        self.phase[mask] = self.rng.integers(0, 2, mask.sum())
        return self.observe()

    def green(self):
        """(n, lanes) True where the lane's light is green."""
        g = np.zeros((self.n, C.LANES), bool)
        for p, lanes in enumerate(C.PHASE_LANES):
            for lane in lanes:
                g[:, lane] = (self.phase == p) & (self.yellow == 0)
        return g

    def step(self, actions):
        a = np.asarray(actions, int).reshape(-1)
        # the lights
        switch = (a == 1) & (self.yellow == 0) & (self.since >= C.MIN_GREEN)
        self.yellow = np.where(switch, C.YELLOW, self.yellow)
        ending = self.yellow == 1                             # the last all-red step: the other phase comes next
        self.yellow = np.maximum(self.yellow - (~switch & (self.yellow > 0)), 0)
        self.phase = np.where(ending, 1 - self.phase, self.phase)
        self.since = np.where(ending | switch, 0, self.since + 1)
        # the cars, front to back: a car moves if the cell ahead is free (and, at the stop line, if green)
        green = self.green()
        cars = self.cars
        moved = np.zeros_like(cars)
        cars[:, :, -1] = False                                # cars on the last cell leave
        for i in range(CELLS - 2, -1, -1):
            go = cars[:, :, i] & ~cars[:, :, i + 1]
            if i == STOP:
                go &= green
                self.passed += go.sum(1)
            cars[:, :, i + 1] |= go
            cars[:, :, i] &= ~go
            moved[:, :, i + 1] = go
            self.wait[:, :, i + 1] = np.where(go, self.wait[:, :, i], self.wait[:, :, i + 1])
        stopped = cars & ~moved
        self.wait = np.where(stopped, self.wait + 1, np.where(cars, self.wait, 0))
        # arrivals: into the first cell if free, otherwise into the spill-back queue
        period = np.minimum(self.t // C.PERIOD, 2)
        rate = self.rates[np.arange(self.n), period]
        arrive = self.rng.random((self.n, C.LANES)) < rate * C.DT
        self.spill += arrive
        enter = (self.spill > 0) & ~cars[:, :, 0]
        cars[:, :, 0] |= enter
        self.wait[:, :, 0] = np.where(enter, 0, self.wait[:, :, 0])
        self.spill -= enter
        self.moved = moved
        waiting = stopped.sum((1, 2)) + self.spill.sum(1)
        self.waited += waiting * C.DT
        self.t += 1
        truncated = self.t >= C.EPISODE_STEPS
        reward = (-waiting * C.REWARD_SCALE).astype(np.float32)
        return self.observe(), reward, np.zeros(self.n, bool), truncated

    def observe(self):
        """Per lane: cars in the 10 cells before the stop line, cars on the whole approach, stopped cars, and the
        spill-back queue; then the phase (one-hot), the yellow, and the time since the light changed."""
        approach = self.cars[:, :, :L]
        near = approach[:, :, L - 10:].sum(2) / 10
        total = approach.sum(2) / L
        stopped = (approach & ~self.moved[:, :, :L]).sum(2) / L
        spill = np.minimum(self.spill / 10, 3)
        phase = np.stack([self.phase == 0, self.phase == 1], 1)
        extra = np.stack([self.yellow > 0, np.minimum(self.since / 60, 2)], 1)
        return np.concatenate([near, total, stopped, spill, phase, extra], 1).astype(np.float32)

    def mean_wait(self):
        """Average seconds each car waited, per environment, for the episode so far (waiting car-seconds per car
        that crossed)."""
        return self.waited / np.maximum(self.passed, 1)
