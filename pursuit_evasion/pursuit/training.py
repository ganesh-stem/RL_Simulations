"""Training the chasers: one PPO policy shared by every chaser (each sees the world from its own position)."""
import time

import fosvirta as fv

from . import config as C
from .arena import OBS, Arena
from .evaluate import test


def make_agent(seed):
    opts = dict(C.PPO)
    hidden = opts.pop("hidden")
    return fv.rl.Agent("ppo", OBS, fv.rl.Discrete(C.ACTIONS), n_envs=C.ARENAS * C.CHASERS, hidden=hidden, seed=seed,
                       **opts)


def train(seed, steps=C.STEPS, checkpoints=16, log=print):
    """Returns (agent, curve); `steps` counts chaser-steps (3 per arena step)."""
    arena = Arena(C.ARENAS, seed=seed + 100)
    agent = make_agent(seed)
    obs = arena.reset()
    rows = C.ARENAS * C.CHASERS
    curve, seconds, done = [], 0.0, 0
    for k in range(1, checkpoints + 1):
        target = steps * k // checkpoints
        t0 = time.perf_counter()
        while done < target:
            nxt, reward, term, trunc = arena.step(agent.act(obs))
            agent.observe(reward, nxt, term, trunc)
            ended = (term | trunc)[::C.CHASERS]
            obs = arena.reset(ended) if ended.any() else nxt
            done += rows
        seconds += time.perf_counter() - t0
        point = {"steps": done, "seconds": round(seconds, 2), **test(agent)}
        curve.append(point)
        t = point["seconds_to_capture"]
        log(f"  PPO team  seed {seed}  {done:>11,} steps  {seconds:6.1f} s  captured {point['captured']:6.1%}"
            f"  in {t:4.1f} s" if t else f"  PPO team  seed {seed}  {done:>11,} steps  {seconds:6.1f} s  captured 0%")
    return agent, curve
