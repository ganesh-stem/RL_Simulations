"""One panel of the arena: the maze, and for each robot its rover, the area its LiDAR sees, its track and its goal."""
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon, RegularPolygon

from . import theme
from .scene import background

# rover outline in robot lengths, nose along +x: a pointed body with a notched tail
ROVER = np.array([[0.75, 0.0], [-0.45, 0.5], [-0.2, 0.0], [-0.45, -0.5]])
TRACK_EVERY = 3            # one track dot every this many steps
SIZE = 1.15                # rover length scale, in cells (the robot has radius 0.3)


class Panel:
    """The artists of one recording on one matplotlib axis; `show(t)` moves them to step t."""

    def __init__(self, ax, rec, robots, title=None):
        self.rec, self.robots = rec, list(robots)
        h, w = rec.cells.shape
        ax.imshow(background(rec.cells), origin="lower", extent=(0, w, 0, h), interpolation="bilinear")
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.set_axis_off()
        self.colors = [to_rgba(theme.robot_color(i)) for i in self.robots]
        self.angles = np.linspace(-np.pi, np.pi, rec.rays.shape[2], endpoint=False)
        self.views = [Polygon(np.zeros((3, 2)), closed=True, fc=c[:3] + (0.08,), ec=c[:3] + (0.30,), lw=0.6,
                              joinstyle="round", zorder=2) for c in self.colors]
        self.tracks = [ax.scatter([], [], s=5, color=c[:3] + (0.55,), linewidths=0, zorder=3) for c in self.colors]
        self.goals = [RegularPolygon(rec.goals[i], 4, radius=0.95, fill=False, lw=1.6, ec=c, zorder=3)
                      for i, c in zip(self.robots, self.colors)]
        self.rovers = [Polygon(ROVER * SIZE, closed=True, fc=c, ec=theme.BACKGROUND, lw=0.9, joinstyle="round",
                               zorder=5) for c in self.colors]
        for art in self.views + self.goals + self.rovers:
            ax.add_patch(art)
        self.crosses = ax.plot([], [], "x", color=theme.CRASH, ms=8, mew=2.2, zorder=7)[0]
        self.title = ax.text(0.02, 0.985, title or rec.label, transform=ax.transAxes, va="top", ha="left",
                             color=theme.TEXT, fontsize=13, fontweight="bold", family=theme.FONT, zorder=10,
                             bbox=dict(boxstyle="round,pad=0.3", fc=theme.BACKGROUND, ec="none", alpha=0.85))
        self.hud = ax.text(0.02, 0.012, "", transform=ax.transAxes, va="bottom", ha="left", color=theme.TEXT,
                           fontsize=9, family=theme.FONT, zorder=10,
                           bbox=dict(boxstyle="round,pad=0.35", fc=theme.BACKGROUND, ec="none", alpha=0.85))

    def show(self, t):
        rec = self.rec
        t = min(t, rec.steps)
        poses, states = rec.poses[t], rec.states[t]
        crashed = []
        for k, i in enumerate(self.robots):
            x, y, a = poses[i]
            state, color = states[i], self.colors[k]
            running = state == theme.RUNNING
            # track: evenly spaced dots along the whole route so far
            self.tracks[k].set_offsets(rec.poses[0:t + 1:TRACK_EVERY, i, :2])
            # rover, turned to its heading
            c, s = np.cos(a), np.sin(a)
            body = ROVER * SIZE @ np.array([[c, s], [-s, c]]) + (x, y)
            self.rovers[k].set_xy(body)
            self.rovers[k].set_alpha(0.35 if state == theme.CRASHED else 1.0)
            # what the LiDAR sees: the area inside the ray end points
            view = self.views[k]
            view.set_visible(running)
            if running:
                d = rec.rays[t, i]
                view.set_xy(np.column_stack([x + d * np.cos(a + self.angles), y + d * np.sin(a + self.angles)]))
            # goal: an outlined pad, filled once its robot arrives
            g = self.goals[k]
            g.set_fill(state == theme.REACHED)
            g.set_facecolor(color[:3] + (0.6,))
            if state == theme.CRASHED:
                crashed.append((x, y))
        self.crosses.set_data(*(np.array(crashed).T if crashed else ([], [])))
        sub = states[self.robots]
        self.hud.set_text(f"Step {t:3d}    Reached {np.sum(sub == theme.REACHED)}    "
                          f"Crashed {np.sum(sub == theme.CRASHED)}    On the way {np.sum(sub == theme.RUNNING)}")
