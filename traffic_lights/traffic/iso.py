"""Isometric projection and boxes. World x points east, y north, z up; one unit is one car length.

The viewer looks from the south-west, so of a box's sides only the south and west faces show, and a point with a
smaller x + y is nearer."""
import numpy as np

SHEAR = 0.5                    # screen height per unit of x + y (a 2:1 isometric view)


def project(x, y, z=0.0):
    """Screen coordinates of world points (arrays allowed)."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    return np.stack([x - y, (x + y) * SHEAR + z], -1)


def box_faces(cx, cy, length, width, height, angle=0.0, z0=0.0):
    """The three visible faces of a box (top, south-facing, west-facing) as screen polygons.

    The box is centred at (cx, cy), `length` along its heading `angle`. Of its four sides, the two facing the
    viewer are returned (the sides whose outward normals point south or west)."""
    c, s = np.cos(angle), np.sin(angle)
    hl, hw = length / 2, width / 2
    corners = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]]) @ np.array([[c, s], [-s, c]]) + (cx, cy)
    top = project(corners[:, 0], corners[:, 1], z0 + height)
    sides = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        normal = np.array([b[1] - a[1], -(b[0] - a[0])])          # outward for counter-clockwise corners
        if normal.sum() < -1e-9:                                   # facing south-west: visible
            quad = project([a[0], b[0], b[0], a[0]], [a[1], b[1], b[1], a[1]], [z0, z0, z0 + height, z0 + height])
            sides.append((quad, "south" if abs(normal[1]) >= abs(normal[0]) else "west"))
    return top, sides


def shade(rgb, factor):
    return tuple(min(1.0, max(0.0, c * factor)) for c in rgb[:3])
