"""Training one agent, with a learning curve: the success rate on unseen mazes measured as training goes on."""
import time

from .envs import make_agent, make_env
from .evaluate import evaluate


def train(algorithm, seed, checkpoints=10, steps=None, log=print):
    """Train `algorithm` with `seed` for its budget (or `steps`), evaluating at `checkpoints` points.

    Returns (agent, curve); curve is a list of {"steps", "seconds", "success", ...}, one per checkpoint."""
    total = steps or algorithm.steps
    env = make_env(algorithm)
    agent = make_agent(algorithm, env, seed)
    curve, seconds, done = [], 0.0, 0
    for k in range(1, checkpoints + 1):
        chunk = total * k // checkpoints - done
        t0 = time.perf_counter()
        agent.train(env, chunk)
        seconds += time.perf_counter() - t0
        done += chunk
        point = {"steps": done, "seconds": round(seconds, 2), **evaluate(agent, algorithm)}
        curve.append(point)
        log(f"  {algorithm.label:8s} seed {seed}  {done:>10,} steps  {seconds:7.1f} s  success {point['success']:6.1%}")
    return agent, curve

