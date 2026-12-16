"""The arena background: a floor with faint cell lines, and walls whose edges glow onto the floor."""
import numpy as np

from . import theme


def _blur(mask, radius):
    """A cheap box blur, applied twice (close to a Gaussian)."""
    out = mask.astype(np.float32)
    for _ in range(2):
        for axis in (0, 1):
            c = np.cumsum(np.pad(out, [(radius + 1, radius) if a == axis else (0, 0) for a in (0, 1)]), axis=axis)
            hi = np.take(c, np.arange(2 * radius + 1, c.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, c.shape[axis] - 2 * radius - 1), axis=axis)
            out = (hi - lo) / (2 * radius + 1)
    return out


def background(cells, scale=10):
    """An RGB image of the map, `scale` pixels per cell. cells[row, col]: nonzero = wall. Row 0 is drawn at the
    bottom (y = 0), matching the robots' coordinates."""
    wall = np.kron(np.asarray(cells) != 0, np.ones((scale, scale), bool))
    h, w = wall.shape
    img = np.empty((h, w, 3), np.float32)
    img[:] = theme.FLOOR

    # faint cell lines on the floor
    grid = np.zeros((h, w), bool)
    grid[::scale, :] = True
    grid[:, ::scale] = True
    img[grid & ~wall] = theme.FLOOR_GRID

    # light spilling from the walls onto the floor
    glow = _blur(wall, scale // 2) * ~wall * theme.GLOW_STRENGTH
    img += glow[..., None] * (np.array(theme.GLOW, np.float32) - img)

    # walls, with a lit rim where they meet the floor
    img[wall] = theme.WALL
    floor = ~wall
    near = np.zeros_like(wall)
    k = max(1, scale // 5)
    for dy, dx in ((k, 0), (-k, 0), (0, k), (0, -k)):
        near |= np.roll(floor, (dy, dx), axis=(0, 1))
    rim = wall & near
    img[rim] = theme.WALL_EDGE
    return np.clip(img, 0, 255).astype(np.uint8)
