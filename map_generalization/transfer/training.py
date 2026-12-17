"""Training one agent on one or several map types, tested on every type as it learns."""
import time

from . import config
from .envs import make_agent, make_env
from .evaluate import test_all


def train(name, seed, steps=config.STEPS, checkpoints=config.CHECKPOINTS, log=print):
    """Train the agent of training set `name` (see config.TRAINING_SETS). With several map types it switches
    type every config.ROTATE_EVERY steps, so it sees each type equally often.

    Returns (agent, curve); each curve point has steps, seconds and {map type: test results}."""
    envs = [make_env(m) for m in config.TRAINING_SETS[name]]
    agent = make_agent(envs[0], seed)
    curve, seconds, done, turn = [], 0.0, 0, 0
    for k in range(1, checkpoints + 1):
        target = steps * k // checkpoints
        t0 = time.perf_counter()
        while done < target:
            chunk = min(config.ROTATE_EVERY, target - done)
            agent.train(envs[turn % len(envs)], chunk)
            done += chunk
            turn += 1
        seconds += time.perf_counter() - t0
        tests = test_all(agent)
        curve.append({"steps": done, "seconds": round(seconds, 2), "tests": tests})
        scores = "  ".join(f"{m} {t['success']:5.1%}" for m, t in tests.items())
        log(f"  {name:9s} seed {seed}  {done:>9,} steps  {seconds:6.1f} s   {scores}")
    return agent, curve
