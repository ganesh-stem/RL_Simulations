"""One panel of the arena: the maze, and each robot with its LiDAR fan, fading trail, heading and goal."""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle

from . import theme
from .scene import background

TRAIL = 45                 # steps of trail behind each robot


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
        self.rays = LineCollection([], linewidths=0.6, zorder=2)
        self.trails = [LineCollection([], linewidths=2.2, capstyle="round", zorder=3) for _ in self.robots]
        self.goals = [Circle(rec.goals[i], 0.9, fill=False, lw=1.8, ec=c, zorder=2) for i, c in zip(self.robots, self.colors)]
        self.halos = [Circle((0, 0), 0.95, fc=c[:3] + (0.25,), ec="none", zorder=4) for c in self.colors]
        self.bodies = [Circle((0, 0), 0.55, fc=c, ec="white", lw=0.8, zorder=5) for c in self.colors]
        self.noses = ax.plot(*np.zeros((2, 0)), color="white", lw=1.6, zorder=6)[0]
        ax.add_collection(self.rays)
        for art in self.trails:
            ax.add_collection(art)
        for art in self.goals + self.halos + self.bodies:
            ax.add_patch(art)
        self.crosses = ax.plot([], [], "x", color=theme.CRASH, ms=9, mew=2.4, zorder=7)[0]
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
        ray_segments, ray_colors, nose = [], [], []
        crashed = []
        for k, i in enumerate(self.robots):
            x, y, a = poses[i]
            state, color = states[i], self.colors[k]
            # trail: older points fade out
            start = max(0, t - TRAIL)
            pts = rec.poses[start:t + 1, i, :2]
            seg = np.stack([pts[:-1], pts[1:]], axis=1) if len(pts) > 1 else np.zeros((0, 2, 2))
            fade = np.linspace(0.05, 0.85, len(seg))
            self.trails[k].set_segments(seg)
            self.trails[k].set_color([color[:3] + (f,) for f in fade])
            # robot
            done = state != theme.RUNNING
            self.bodies[k].center = self.halos[k].center = (x, y)
            self.bodies[k].set_alpha(0.35 if state == theme.CRASHED else 1.0)
            self.halos[k].set_visible(not done)
            # goal: pulses while the robot is on its way, fills in when reached
            g = self.goals[k]
            g.set_radius(0.9 + 0.25 * np.sin(t * 0.25 + k))
            g.set_fill(state == theme.REACHED)
            g.set_facecolor(color[:3] + (0.45,))
            if done:
                if state == theme.CRASHED:
                    crashed.append((x, y))
                continue
            nose.append([[x, x + 0.9 * np.cos(a), np.nan], [y, y + 0.9 * np.sin(a), np.nan]])
            # LiDAR fan
            for ang, d in zip(a + _angles(rec), rec.rays[t, i]):
                ray_segments.append([(x, y), (x + d * np.cos(ang), y + d * np.sin(ang))])
                ray_colors.append(color[:3] + (0.32,))
        self.rays.set_segments(ray_segments)
        self.rays.set_color(ray_colors)
        if nose:
            nx = np.concatenate([n[0] for n in nose])
            ny = np.concatenate([n[1] for n in nose])
            self.noses.set_data(nx, ny)
        else:
            self.noses.set_data([], [])
        self.crosses.set_data(*(np.array(crashed).T if crashed else ([], [])))
        sub = states[self.robots]
        self.hud.set_text(f"step {t:3d}    reached {np.sum(sub == theme.REACHED)}    "
                          f"crashed {np.sum(sub == theme.CRASHED)}    on the way {np.sum(sub == theme.RUNNING)}")


def _angles(rec):
    n = rec.rays.shape[2]
    return np.linspace(-np.pi, np.pi, n, endpoint=False)
