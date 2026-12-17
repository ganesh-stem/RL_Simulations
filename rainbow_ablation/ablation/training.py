"""Training one variant, tested on unseen mazes as it learns."""
import time

from . import config
from .envs import make_agent, make_env
from .evaluate import test


def train(variant, seed, steps=config.STEPS, checkpoints=config.CHECKPOINTS, log=print):
    """Returns (agent, curve); each curve point has steps, seconds and the test results on unseen mazes."""
    env = make_env()
    agent = make_agent(variant, env, seed)
    curve, seconds, done = [], 0.0, 0
    for k in range(1, checkpoints + 1):
        chunk = steps * k // checkpoints - done
        t0 = time.perf_counter()
        agent.train(env, chunk)
        seconds += time.perf_counter() - t0
        done += chunk
        point = {"steps": done, "seconds": round(seconds, 2), **test(agent, "maze")}
        curve.append(point)
        log(f"  {variant.label:16s} seed {seed}  {done:>9,} steps  {seconds:6.1f} s  success {point['success']:6.1%}"
            f"  crashed {point['crashed']:6.1%}")
    return agent, curve
