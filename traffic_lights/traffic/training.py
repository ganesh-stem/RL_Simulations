"""Training the light controller with PPO on N_ENVS intersections at once."""
import time

import fosvirta as fv

from . import config as C
from .evaluate import test
from .intersection import OBS, Intersection


def make_agent(seed):
    opts = dict(C.PPO)
    hidden = opts.pop("hidden")
    return fv.rl.Agent("ppo", OBS, fv.rl.Discrete(2), n_envs=C.N_ENVS, hidden=hidden, seed=seed, **opts)


def train(seed, steps=C.STEPS, checkpoints=10, log=print):
    """Returns (agent, curve); each point has steps, seconds and the test results (mean wait per car)."""
    j = Intersection(C.N_ENVS, seed=seed + 100)
    agent = make_agent(seed)
    obs = j.reset()
    curve, seconds, done = [], 0.0, 0
    for k in range(1, checkpoints + 1):
        target = steps * k // checkpoints
        t0 = time.perf_counter()
        while done < target:
            nxt, reward, term, trunc = j.step(agent.act(obs))
            agent.observe(reward, nxt, term, trunc)
            obs = j.reset(trunc) if trunc.any() else nxt
            done += C.N_ENVS
        seconds += time.perf_counter() - t0
        point = {"steps": done, "seconds": round(seconds, 2), **test(agent)}
        curve.append(point)
        log(f"  PPO  seed {seed}  {done:>10,} steps  {seconds:6.1f} s  mean wait {point['mean_wait']:5.1f} s/car  "
            f"through {point['passed']:5.0f}")
    return agent, curve
