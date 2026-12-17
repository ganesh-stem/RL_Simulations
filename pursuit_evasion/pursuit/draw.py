"""One arena panel: floor, raised pillars (2.5D), three chasers and the evader with dotted tracks, and a burst of
light at the capture."""
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle

from . import config as C
from . import theme

LIFT = 0.45                # pillar tops are drawn this much higher than their base (2.5D)
ARROW = np.array([[0.62, 0.0], [-0.42, 0.38], [-0.22, 0.0], [-0.42, -0.38]])
TRACK_EVERY = 3


class ArenaPanel:
    def __init__(self, ax, title):
        self.ax = ax
        L = C.SIZE
        ax.set_xlim(-0.6, L + 0.6)
        ax.set_ylim(-0.6, L + 1.6)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.add_patch(Rectangle((0, 0), L, L, fc=theme.FLOOR, ec=theme.BORDER, lw=2.0, zorder=0))
        for v in range(1, int(L)):
            ax.plot([v, v], [0, L], color=theme.FLOOR_LINE, lw=0.5, zorder=0.5)
            ax.plot([0, L], [v, v], color=theme.FLOOR_LINE, lw=0.5, zorder=0.5)
        self.static = []
        self.tracks = [ax.scatter([], [], s=4, color=to_rgba(c, 0.6), linewidths=0, zorder=3) for c in theme.CHASERS]
        self.e_track = ax.scatter([], [], s=4, color=to_rgba(theme.EVADER, 0.6), linewidths=0, zorder=3)
        self.chasers = [ax.add_patch(Polygon(ARROW, closed=True, fc=c, ec=theme.BACKGROUND, lw=0.8, zorder=6))
                        for c in theme.CHASERS]
        self.reach = [ax.add_patch(Circle((0, 0), C.CAPTURE_RADIUS, fc="none", ec=to_rgba(c, 0.35), lw=0.8,
                                          zorder=5)) for c in theme.CHASERS]
        self.e_glow = ax.add_patch(Circle((0, 0), 0.75, fc=to_rgba(theme.EVADER, 0.25), ec="none", zorder=6))
        self.evader = ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc=theme.EVADER, ec="white", lw=0.8,
                                           zorder=7))
        self.burst = ax.add_patch(Circle((0, 0), 0.1, fc="none", ec=theme.CAUGHT, lw=2.5, zorder=8, visible=False))
        self.title = ax.text(0, L + 1.0, title, color=theme.TEXT, fontsize=15, fontweight="bold", family=theme.FONT,
                             va="center")
        self.status = ax.text(L, L + 1.0, "", color=theme.TEXT_DIM, fontsize=12, family=theme.FONT, va="center",
                              ha="right")

    def set_episode(self, ep):
        """Draw the pillars of a new episode."""
        for art in self.static:
            art.remove()
        self.static = []
        self.ep = ep
        for (x, y), r in zip(ep.pillars, ep.radii):
            self.static += [
                self.ax.add_patch(Ellipse((x + 0.25, y - 0.25), 2 * r, 2 * r * 0.9, fc=(0, 0, 0, 0.35), ec="none",
                                          zorder=1)),
                self.ax.add_patch(Rectangle((x - r, y), 2 * r, LIFT, fc=theme.PILLAR_SIDE, ec="none", zorder=1.5)),
                self.ax.add_patch(Circle((x, y), r, fc=theme.PILLAR_SIDE, ec="none", zorder=1.4)),
                self.ax.add_patch(Circle((x, y + LIFT), r, fc=theme.PILLAR_TOP, ec=theme.PILLAR_RIM, lw=1.0,
                                         zorder=2)),
            ]

    def show(self, t):
        ep = self.ep
        t = min(t, ep.steps)
        for i in range(C.CHASERS):
            p = ep.chasers[t, i]
            q = ep.chasers[max(t - 1, 0), i]
            heading = np.arctan2(*(p - q)[::-1]) if np.any(p != q) else 0.0
            c, s = np.cos(heading), np.sin(heading)
            self.chasers[i].set_xy(ARROW @ np.array([[c, s], [-s, c]]) + p)
            self.reach[i].center = p
            self.tracks[i].set_offsets(ep.chasers[0:t + 1:TRACK_EVERY, i])
        e = ep.evader[t]
        diamond = np.array([[0.45, 0], [0, 0.45], [-0.45, 0], [0, -0.45]]) + e
        self.evader.set_xy(diamond)
        self.e_glow.center = e
        self.e_track.set_offsets(ep.evader[0:t + 1:TRACK_EVERY])
        seconds = t * C.DT
        if t == ep.steps and ep.captured:
            self.status.set_text(f"Caught in {seconds:4.1f} s")
            self.status.set_color(theme.TEXT)
        elif t == ep.steps:
            self.status.set_text("Escaped (30 s)")
            self.status.set_color(theme.TEXT_DIM)
        else:
            self.status.set_text(f"{seconds:4.1f} s")
            self.status.set_color(theme.TEXT_DIM)

    def burst_at(self, frames_since_capture):
        """A ring of light growing from the capture point (call after show)."""
        if frames_since_capture is None or frames_since_capture > 18:
            self.burst.set_visible(False)
            return
        self.burst.set_visible(True)
        self.burst.center = self.ep.evader[-1]
        self.burst.set_radius(0.3 + frames_since_capture * 0.22)
        self.burst.set_alpha(1 - frames_since_capture / 19)
