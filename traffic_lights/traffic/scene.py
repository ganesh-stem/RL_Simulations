"""The still parts of the isometric intersection: ground, roads and stop lines, lit buildings, a
parking lot.

World layout: the junction is the square [-1, 1] x [-1, 1]; each road is two lanes wide; VIEW cells of each arm are
drawn. Layers (zorder): ground 0-2, the far buildings 3, far cars 4, the near buildings 5, near cars and lights 6+."""
import numpy as np
from matplotlib.patches import Polygon

from . import iso

VIEW = 11                      # cells of each arm that are drawn

GROUND = "#0b1220"
SIDEWALK = "#1a2436"
ASPHALT = "#151b27"
MARKING = "#c9d4e6"
YELLOW_LINE = "#d9a441"
LOT = "#1b2232"
LOT_LINE = "#56627a"
PARKED = ["#7a8597", "#5b3a4a", "#3d4f6e", "#8c7a5b", "#4a5a52", "#a3a9b5"]
LAMP = "#ffd58a"
BUILDING = ["#2b3a5c", "#33446b", "#27344f", "#3a4a70"]
WINDOW_ON = "#ffd58a"
WINDOW_OFF = "#1c2740"
FAR, NEAR = 3, 5


def _quad(ax, xs, ys, color, z=0.0, zorder=1.0, **kw):
    ax.add_patch(Polygon(iso.project(xs, ys, z), closed=True, fc=color, ec=kw.pop("ec", "none"), zorder=zorder, **kw))


def ground(ax):
    V = VIEW + 1
    _quad(ax, [-V, V, V, -V], [-V, -V, V, V], GROUND, zorder=0)
    # sidewalks along the roads, then asphalt
    for lo, hi in ((-1.6, 1.6),):
        _quad(ax, [lo, hi, hi, lo], [-V, -V, V, V], SIDEWALK, zorder=0.5)
        _quad(ax, [-V, V, V, -V], [lo, lo, hi, hi], SIDEWALK, zorder=0.5)
    _quad(ax, [-1, 1, 1, -1], [-V, -V, V, V], ASPHALT, zorder=1)
    _quad(ax, [-V, V, V, -V], [-1, -1, 1, 1], ASPHALT, zorder=1)
    # centre lines (double yellow) and lane edges, stopping at the junction
    for sgn in (-1, 1):
        for off in (-0.04, 0.04):
            ax.plot(*iso.project([off, off], [sgn * 1.2, sgn * V]).T, color=YELLOW_LINE, lw=0.8, zorder=1.2)
            ax.plot(*iso.project([sgn * 1.2, sgn * V], [off, off]).T, color=YELLOW_LINE, lw=0.8, zorder=1.2)
    # a stop line where each inbound lane meets the junction
    for xs, ys in (([0.05, 0.95], [-1.02, -1.02]), ([-0.95, -0.05], [1.02, 1.02]),
                   ([-1.02, -1.02], [-0.95, -0.05]), ([1.02, 1.02], [0.05, 0.95])):
        ax.plot(*iso.project(xs, ys).T, color=MARKING, lw=1.8, zorder=1.3)


def _building(ax, x0, y0, x1, y1, h, color, rng, zorder):
    """A lit block: top, south and west faces, with rows of windows on the visible faces."""
    top = iso.project([x0, x1, x1, x0], [y0, y0, y1, y1], h)
    south = iso.project([x0, x1, x1, x0], [y0, y0, y0, y0], [0, 0, h, h])
    west = iso.project([x0, x0, x0, x0], [y1, y0, y0, y1], [0, 0, h, h])
    rgb = np.array([int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    for poly, f in ((west, 0.6), (south, 0.8), (top, 1.15)):
        ax.add_patch(Polygon(poly, closed=True, fc=iso.shade(rgb, f), ec=iso.shade(rgb, 1.4), lw=0.4,
                             zorder=zorder + (20 - x0 - y0) * 1e-3))
    # windows: a grid on each visible face, some lit
    for ax0, ay0, ax1, ay1 in ((x0, y0, x1, y0), (x0, y1, x0, y0)):          # south face, west face
        length = abs(ax1 - ax0) + abs(ay1 - ay0)
        cols = max(1, int(length / 0.9))
        rows = max(1, int(h / 0.9))
        for r in range(rows):
            for c in range(cols):
                f = (c + 0.5) / cols
                wx, wy = ax0 + (ax1 - ax0) * f, ay0 + (ay1 - ay0) * f
                z = (r + 0.4) / rows * h
                pt = iso.project(wx, wy, z)
                lit = rng.random() < 0.35
                ax.add_patch(Polygon(pt + np.array([[-0.12, -0.12], [0.12, -0.12], [0.12, 0.14], [-0.12, 0.14]]),
                                     closed=True, fc=WINDOW_ON if lit else WINDOW_OFF, ec="none", alpha=0.9 if lit else 1,
                                     zorder=zorder + (20 - x0 - y0) * 1e-3 + 1e-4))


def buildings(ax, seed=3):
    """Blocks on the north-west, north-east and south-east corners (far, so they never hide the near roads); a
    parking lot on the south-west corner."""
    rng = np.random.default_rng(seed)
    V = VIEW
    lots = {
        "ne": [(2.2, 2.2, 5.6, 5.2), (6.2, 2.2, 10.5, 5.0), (2.2, 5.9, 5.2, 10.5), (5.9, 5.7, 10.5, 10.5)],
        "nw": [(-5.8, 2.2, -2.2, 5.6), (-10.5, 2.2, -6.5, 5.2), (-5.4, 6.3, -2.2, 10.5)],
        "se": [(2.2, -5.8, 5.6, -2.2), (2.2, -10.5, 5.2, -6.5), (6.3, -5.4, 10.5, -2.2)],
    }
    for corner, blocks in lots.items():
        for x0, y0, x1, y1 in blocks:
            h = rng.uniform(2.0, 4.5) if corner == "ne" else rng.uniform(1.6, 3.6)
            color = BUILDING[rng.integers(0, len(BUILDING))]
            _building(ax, x0, y0, min(x1, V), min(y1, V), h, color, rng, FAR if corner == "ne" else NEAR)
    _parking(ax, rng, V)


def _parking(ax, rng, V):
    """A parking lot on the near corner: low, so it never hides the roads. Painted bays, parked cars (boxes like
    the traffic, in muted colours) and street lamps."""
    _quad(ax, [-V, -2.0, -2.0, -V], [-V, -V, -2.0, -2.0], LOT, zorder=0.6)
    rows = [-3.6, -6.4, -9.2]                                   # y of each row of bays (cars point north-south)
    xs = np.arange(-V + 1.0, -2.6, 1.0)
    for y in rows:
        for x in np.append(xs - 0.5, xs[-1] + 0.5):             # bay lines
            ax.plot(*iso.project([x, x], [y - 0.55, y + 0.55]).T, color=LOT_LINE, lw=0.6, zorder=0.7)
        for x in xs:
            if rng.random() < 0.65:
                color = np.array([int(c[i:i + 2], 16) / 255 for c in [PARKED[rng.integers(0, len(PARKED))]]
                                  for i in (1, 3, 5)])
                top, sides = iso.box_faces(x, y, 0.5, 0.78, 0.34, 0.0)
                z = scene_depth(x, y)
                for poly, kind in sides:
                    ax.add_patch(Polygon(poly, closed=True, fc=iso.shade(color, 0.55 if kind == "west" else 0.75),
                                         ec="#05070c", lw=0.3, zorder=z))
                ax.add_patch(Polygon(top, closed=True, fc=tuple(color), ec="#05070c", lw=0.3, zorder=z + 1e-5))
    for x, y in ((-3.0, -5.0), (-8.0, -5.0), (-3.0, -10.6), (-8.0, -10.6)):  # lamps between the rows
        base, top = iso.project(x, y, 0), iso.project(x, y, 1.6)
        t = np.linspace(0, 2 * np.pi, 24)
        ax.plot([base[0], top[0]], [base[1], top[1]], color="#4a5568", lw=1.2, zorder=scene_depth(x, y))
        ax.add_patch(Polygon(top + 0.16 * np.c_[np.cos(t), np.sin(t)], closed=True, fc=LAMP, ec="none",
                             zorder=scene_depth(x, y) + 1e-5))


def scene_depth(x, y):
    """zorder of an object on the near corner: above the roads, nearer objects drawn later."""
    return NEAR + 0.5 + (20 - x - y) * 1e-3
