"""The scripted evader: it tries EVADER_DIRECTIONS directions, looks EVADER_LOOKAHEAD steps ahead along each, and
runs toward the point that is farthest from its nearest chaser, keeping clear of walls and pillars."""
import numpy as np

from . import config as C

ANGLES = np.linspace(0, 2 * np.pi, C.EVADER_DIRECTIONS, endpoint=False)
CANDIDATES = np.c_[np.cos(ANGLES), np.sin(ANGLES)]


def evader_direction(arena):
    """(arenas, 2) unit directions for the evaders of a batched Arena."""
    reach = C.EVADER_SPEED * C.DT * C.EVADER_LOOKAHEAD
    pts = arena.evader[:, None] + CANDIDATES[None] * reach                   # (n, D, 2)
    # how close the nearest chaser would be (chasers also move toward the point meanwhile)
    chase = C.CHASER_SPEED * C.DT * C.EVADER_LOOKAHEAD
    d_chaser = np.linalg.norm(pts[:, :, None] - arena.chasers[:, None], axis=-1).min(-1) - chase
    # room around the point: walls and pillars
    wall = np.minimum(pts, C.SIZE - pts).min(-1)
    pillar = (np.linalg.norm(pts[:, :, None] - arena.pillars[:, None], axis=-1) - arena.radii[:, None]).min(-1)
    clearance = np.minimum(wall, pillar)
    score = d_chaser - 3.0 * np.maximum(0.0, 1.5 - clearance) - 10.0 * (clearance < C.BODY_RADIUS)
    score = score + arena.rng.normal(0, 0.05, score.shape)                   # break ties
    return CANDIDATES[score.argmax(1)]
