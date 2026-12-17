"""One isometric intersection panel: the still scene, then cars (coloured by how long they have waited), the traffic
lights, the hidden queues past the edge of the view, and a heads-up line."""
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

from . import config as C
from . import iso, scene
from .intersection import L

# lane k: where it starts and which way it runs; a car on cell i sits at start + (i + 0.5) * heading
STARTS = np.array([[0.5, -(L + 1)], [-0.5, L + 1], [-(L + 1), -0.5], [L + 1, 0.5]])
HEADINGS = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])
ANGLES = np.arctan2(HEADINGS[:, 1], HEADINGS[:, 0])
# where each lane's light stands (right side of the road, before the junction)
LIGHTS = np.array([[1.35, -1.9], [-1.35, 1.9], [-1.9, -1.35], [1.9, 1.35]])
WAIT_COLORS = LinearSegmentedColormap.from_list("wait", ["#8fe3ff", "#ffd166", "#ff8c42", "#ff4d6d"])
TEXT, TEXT_DIM, BG = "#e6edf7", "#8a97ad", "#070b16"


def cell_xy(lane, i):
    return STARTS[lane] + (np.asarray(i, float)[..., None] + 0.5) * HEADINGS[lane]


def visible(lane, i):
    """Cells inside the drawn window (scene.VIEW cells from the junction on each side)."""
    return (np.asarray(i) >= L - scene.VIEW) & (np.asarray(i) <= L + 1 + scene.VIEW)


class Panel:
    def __init__(self, ax, title, seed=3):
        self.ax = ax
        V = scene.VIEW + 1
        lo, hi = iso.project([-V, V], [V, -V]), iso.project([-V, V], [-V, V], [0, 7])
        ax.set_xlim(lo[0, 0] - 0.5, lo[1, 0] + 0.5)
        ax.set_ylim(hi[0, 1] - 0.5, hi[1, 1] + 3.5)              # headroom for the title and the heads-up line
        ax.set_aspect("equal")
        ax.set_axis_off()
        scene.ground(ax)
        scene.buildings(ax, seed)
        self.far = PolyCollection([], zorder=scene.FAR + 1, linewidths=0.3)
        self.near = PolyCollection([], zorder=scene.NEAR + 1, linewidths=0.3)
        ax.add_collection(self.far)
        ax.add_collection(self.near)
        # traffic lights: a pole and a lamp per approach
        self.lamps = []
        for x, y in LIGHTS:
            base, top = iso.project(x, y, 0), iso.project(x, y, 1.8)
            depth = scene.NEAR + 1.5 if x + y <= 0 else scene.FAR + 1.5
            ax.plot([base[0], top[0]], [base[1], top[1]], color="#4a5568", lw=1.6, zorder=depth)
            glow = ax.add_patch(Circle(top, 0.75, fc="none", ec="none", zorder=depth, alpha=0.35))
            lamp = ax.add_patch(Circle(top, 0.32, fc="#ff4d6d", ec="#0b0f18", lw=0.8, zorder=depth + 0.01))
            self.lamps.append((glow, lamp))
        # hidden queue counters at the far end of each inbound arm
        self.hidden = []
        for lane in range(4):
            p = iso.project(*cell_xy(lane, L - scene.VIEW - 1), 0.2)
            self.hidden.append(ax.text(*p, "", color=TEXT, fontsize=9, ha="center", va="center", zorder=9,
                                       bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="#ff8c42", lw=0.8)))
        self.title = ax.text(0.01, 0.98, title, transform=ax.transAxes, color=TEXT, fontsize=15, fontweight="bold",
                             va="top", zorder=10)
        self.hud = ax.text(0.01, 0.89, "", transform=ax.transAxes, color=TEXT_DIM, fontsize=11, va="top", zorder=10,
                           linespacing=1.5)

    def show(self, frame, f):
        """frame: a recorded step (see record.Frame); f in [0, 1): how far between the previous step and this."""
        far, near = [], []
        for lane in range(4):
            cells = np.flatnonzero(frame.cars[lane])
            moved = frame.moved[lane][cells]
            pos = cells - (1 - f) * moved                           # slide in from the previous cell
            keep = visible(lane, pos)
            for p, w in zip(pos[keep], frame.wait[lane][cells][keep]):
                x, y = cell_xy(lane, p)
                rgb = np.array(WAIT_COLORS(min(w / 25.0, 1.0))[:3])
                top, sides = iso.box_faces(x, y, 0.78, 0.5, 0.36, ANGLES[lane])
                polys = [(s, iso.shade(rgb, 0.55 if kind == "west" else 0.75)) for s, kind in sides]
                polys.append((top, tuple(rgb)))
                (near if x + y <= 0 else far).append((x + y, polys))
        for coll, items in ((self.far, far), (self.near, near)):
            items.sort(key=lambda it: -it[0])                       # far to near
            verts = [p for _, polys in items for p, _ in polys]
            colors = [c for _, polys in items for _, c in polys]
            coll.set_verts(verts)
            coll.set_facecolor(colors)
            coll.set_edgecolor([(0.03, 0.05, 0.09, 0.8)] * len(verts))
        # lights: green for the phase, amber while it is ending (all-red), red otherwise
        for lane, (glow, lamp) in enumerate(self.lamps):
            mine = lane in C.PHASE_LANES[frame.phase]
            color = "#ff4d6d" if not mine else ("#ffb347" if frame.yellow else "#4ade80")
            lamp.set_facecolor(color)
            glow.set_facecolor(color)
        for lane, txt in enumerate(self.hidden):
            beyond = int(frame.cars[lane][:L - scene.VIEW].sum()) + int(frame.spill[lane])
            txt.set_text(f"+{beyond}" if beyond else "")
            txt.set_visible(beyond > 0)
        m, s = divmod(int(frame.t), 60)
        self.hud.set_text(f"{m:02d}:{s:02d}    {frame.pattern.capitalize()}\n"
                          f"Waiting now {frame.waiting:3d}    Average wait {frame.mean_wait:4.1f} s per car")
