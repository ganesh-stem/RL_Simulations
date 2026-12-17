"""One panel of the windy cliff in 2.5D: raised walls, flickering lava, wind streaks, a crowd of walkers that move
smoothly between cells, and a glow on every cell they have walked through."""
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from . import theme
from .cliff import LAVA, WALL

LIFT = 0.32                # how far wall tops are raised (cells)
SUBSTEPS = 4               # frames per environment step (smooth movement)


def _ease(f):
    return f * f * (3 - 2 * f)


class Board:
    """The artists of one recording on one axis; show(frame) draws frame number `frame` (SUBSTEPS per step)."""

    def __init__(self, ax, rec, color, title):
        self.rec, self.ax = rec, ax
        self.color = to_rgba(color)
        h, w = rec.cells.shape
        self.h, self.w = h, w
        ax.set_xlim(-0.3, w + 0.3)
        ax.set_ylim(-0.4, h + LIFT + 1.25)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.add_patch(Rectangle((0, 0), w, h, fc=theme.FLOOR, ec="none", zorder=0))
        for x in range(w + 1):
            ax.plot([x, x], [0, h], color=theme.FLOOR_LINE, lw=0.6, zorder=0.5)
        for y in range(h + 1):
            ax.plot([0, w], [y, y], color=theme.FLOOR_LINE, lw=0.6, zorder=0.5)
        # where walkers have been: a glow in the agent's colour, brighter with more visits
        self.visits = np.zeros((h, w))
        rgba = np.zeros((h, w, 4))
        rgba[..., :3] = self.color[:3]
        self.heat = ax.imshow(rgba, extent=(0, w, 0, h), origin="lower", interpolation="bicubic", zorder=1)
        # lava, flickering
        lava = [(x, y) for y in range(h) for x in range(w) if rec.cells[y, x] == LAVA]
        self.lava = PatchCollection([Rectangle((x, y), 1, 1) for x, y in lava], zorder=2, linewidths=0)
        ax.add_collection(self.lava)
        self.lava_glow = ax.add_patch(Rectangle((min(x for x, _ in lava), 0.95), len(lava), 0.25,
                                                fc=theme.LAVA_GLOW, ec="none", alpha=0.25, zorder=2.5))
        self.flicker = np.random.default_rng(0).random((4096, len(lava)))
        # walls: a dark front face, a lit top raised by LIFT, a bright rim. The bottom row's walls (beside the
        # lava, under the start and goal) stay flat so that they do not cover the pads behind them.
        for x in range(w):
            if rec.cells[0, x] == WALL:
                ax.add_patch(Rectangle((x, 0), 1, 1, fc=theme.WALL_FRONT, ec=theme.WALL_EDGE, lw=0.5, zorder=1.5))
        for y in range(1, h):
            for x in range(w):
                if rec.cells[y, x] == WALL:
                    ax.add_patch(Rectangle((x, y), 1, LIFT, fc=theme.WALL_FRONT, ec="none", zorder=3 + (h - y) * 0.01))
                    ax.add_patch(Rectangle((x, y + LIFT), 1, 1, fc=theme.WALL_TOP, ec=theme.WALL_EDGE, lw=0.5,
                                           zorder=3.005 + (h - y) * 0.01))
        # start and goal pads
        sx, sy = rec.start
        gx, gy = rec.goal
        ax.add_patch(Rectangle((sx + 0.12, sy + 0.12), 0.76, 0.76, fc="none", ec=theme.START, lw=1.4, ls="--",
                               zorder=2))
        ax.add_patch(Rectangle((gx + 0.1, gy + 0.1), 0.8, 0.8, fc=to_rgba(theme.GOAL, 0.18), ec=theme.GOAL, lw=1.8,
                               zorder=2))
        ax.text(sx + 0.5, sy + 0.5, "S", ha="center", va="center", color=theme.START, fontsize=9, zorder=2)
        ax.text(gx + 0.5, gy + 0.5, "G", ha="center", va="center", color=theme.GOAL, fontsize=10,
                fontweight="bold", zorder=2)
        # wind streaks drifting down
        rng = np.random.default_rng(1)
        self.wind_xy = np.c_[rng.uniform(0, w, 26), rng.uniform(0, h, 26)]
        self.wind = [ax.plot([], [], color=theme.WIND, lw=0.8, alpha=0.18, zorder=4)[0] for _ in range(26)]
        # walkers: a soft glow under a bright core, a shadow on the floor
        n = rec.pos.shape[1]
        self.jitter = np.random.default_rng(2).uniform(-0.22, 0.22, (n, 2))
        self.shadow = ax.scatter(np.zeros(n), np.zeros(n), s=30, color=(0, 0, 0, 0.45), linewidths=0, zorder=5)
        self.glow = ax.scatter(np.zeros(n), np.zeros(n), s=90, color=self.color[:3] + (0.22,), linewidths=0, zorder=6)
        self.core = ax.scatter(np.zeros(n), np.zeros(n), s=20, color=self.color, edgecolors="white", linewidths=0.4,
                               zorder=7)
        self.splash = ax.scatter([], [], s=[], color=theme.SPLASH, linewidths=0, zorder=6.5)
        self.arrows = ax.scatter([], [], marker="v", s=28, color=theme.WIND, alpha=0.8, linewidths=0, zorder=7.5)
        self.title = ax.text(0.0, h + LIFT + 0.95, title, color=theme.TEXT, fontsize=13, fontweight="bold",
                             family=theme.FONT, va="center")
        self.stats = ax.text(w, h + LIFT + 0.95, "", color=theme.TEXT_DIM, fontsize=10, family=theme.FONT,
                             va="center", ha="right")
        self.events = []          # (frame, x, y) of recent falls, for the splashes
        self.tally = {"reached": 0, "fell": 0}
        self.last_step = 0

    def frames(self):
        return self.rec.steps * SUBSTEPS + 1

    def show(self, frame):
        rec = self.rec
        k, sub = divmod(frame, SUBSTEPS)
        k = min(k, rec.steps)
        f = _ease(sub / SUBSTEPS) if k < rec.steps else 1.0
        cur = rec.pos[k]
        nxt = rec.pos[min(k + 1, rec.steps)]
        restart = rec.restart[min(k + 1, rec.steps)]
        prev = np.where(restart[:, None], rec.start, cur)
        xy = prev + (nxt - prev) * f + 0.5 + self.jitter
        # count events and visits once per step
        while self.last_step < k:
            self.last_step += 1
            s = self.last_step
            self.tally["reached"] += int(rec.reached[s].sum())
            self.tally["fell"] += int(rec.fell[s].sum())
            for x, y in rec.pos[s][rec.fell[s]]:
                self.events.append((frame, x + 0.5, y + 0.5))
            p = rec.pos[s]
            np.add.at(self.visits, (p[:, 1], p[:, 0]), 1)
        heat = self.heat.get_array()
        heat[..., 3] = 0.85 * (1 - np.exp(-self.visits / 25.0))
        self.heat.set_data(heat)
        # walkers that just fell stay hidden until they restart
        hidden = rec.fell[min(k + 1, rec.steps)] & (f > 0.6)
        for art, size in ((self.glow, 90), (self.core, 20), (self.shadow, 30)):
            art.set_sizes(np.where(hidden, 0, size))
        self.shadow.set_offsets(xy + [0.12, -0.12])
        self.glow.set_offsets(xy)
        self.core.set_offsets(xy)
        gusted = rec.gust[min(k + 1, rec.steps)] & (f < 0.8)
        self.arrows.set_offsets(xy[gusted] + [0, 0.42] if gusted.any() else np.zeros((0, 2)))
        # splashes grow and fade over about 0.5 s
        self.events = [e for e in self.events if frame - e[0] < 16]
        if self.events:
            age = np.array([frame - e[0] for e in self.events])
            self.splash.set_offsets(np.array([e[1:] for e in self.events]))
            self.splash.set_sizes(40 + age * 22)
            self.splash.set_alpha(None)
            self.splash.set_facecolor([to_rgba(theme.SPLASH, 0.7 * (1 - a / 16)) for a in age])
        else:
            self.splash.set_offsets(np.zeros((0, 2)))
        # lava flicker and wind drift
        fl = self.flicker[frame % len(self.flicker)]
        lo, mid, hi = (np.array(to_rgba(c)) for c in theme.LAVA)
        self.lava.set_facecolor([mid + (hi - mid) * v if v > 0.5 else lo + (mid - lo) * v * 2 for v in fl])
        self.lava_glow.set_alpha(0.18 + 0.1 * np.sin(frame * 0.3))
        for i, line in enumerate(self.wind):
            x, y = self.wind_xy[i]
            y = (y - frame * 0.05) % (self.h + 0.5)
            line.set_data([x, x], [y, y + 0.6])
        done = self.tally["reached"] + self.tally["fell"]
        self.stats.set_text(f"Reached {self.tally['reached']}    Fell {self.tally['fell']}"
                            + (f"    ({100 * self.tally['fell'] / done:.0f}% fell)" if done else ""))
