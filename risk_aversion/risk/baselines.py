"""Two scripted policies, always the edge or always the safe route: what each route is worth, for reference."""
import numpy as np

from .cliff import DOWN, RIGHT, UP, WindyCliff
from .evaluate import cvar

SAFE_ROW = 4


def action(route, pos, width):
    x, y = pos[:, 0], pos[:, 1]
    a = np.full(len(x), RIGHT)
    if route == "edge":
        a[y > 1] = DOWN                                 # pushed off the edge row? (cannot happen: walls) go back
        a[y == 1] = RIGHT
        return a
    a[(x < width - 1) & (y < SAFE_ROW)] = UP           # climb to the safe row (only possible in the side gaps)
    a[(x < width - 1) & (y >= SAFE_ROW)] = RIGHT
    a[x == width - 1] = DOWN
    return a


def measure(route, episodes=4096, seed=1, max_steps=60):
    """Mean return, mean of the worst 25% and 50%, share that fell, for a scripted route."""
    env = WindyCliff(episodes, seed=seed)
    env.reset()
    ret = np.zeros(env.n)
    done = np.zeros(env.n, bool)
    fell = np.zeros(env.n, bool)
    for _ in range(max_steps):
        _, r, term, trunc = env.step(action(route, env.pos, env.w))
        ret += r * ~done
        fell |= ~done & env.last["fell"]
        done |= term | trunc
    return {"mean_return": float(ret.mean()), "cvar25": cvar(ret, 0.25), "cvar50": cvar(ret, 0.5),
            "fell": float(fell.mean())}
