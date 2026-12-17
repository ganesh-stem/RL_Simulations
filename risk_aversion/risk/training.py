"""Training an agent on the windy cliff with act / observe, resetting each episode as it ends."""
import time

import fosvirta as fv

from . import config
from .cliff import WindyCliff
from .evaluate import test


def make_agent(spec, seed):
    return fv.rl.Agent(spec.algorithm, WindyCliff(1).observation_size, fv.rl.Discrete(4), n_envs=config.N_ENVS,
                       seed=seed, **config.COMMON, **spec.options)


def train(spec, seed, steps=config.STEPS, checkpoints=5, log=print):
    """Returns (agent, curve); each curve point has steps, seconds and test results (see evaluate.test)."""
    env = WindyCliff(config.N_ENVS, seed=seed + 1000)
    agent = make_agent(spec, seed)
    obs = env.reset()
    curve, seconds, done = [], 0.0, 0
    per_check = steps // checkpoints
    for k in range(1, checkpoints + 1):
        t0 = time.perf_counter()
        for _ in range(per_check // config.N_ENVS):
            nxt, reward, term, trunc = env.step(agent.act(obs))
            agent.observe(reward, nxt, term, trunc)
            ended = term | trunc
            obs = env.reset(ended) if ended.any() else nxt
        seconds += time.perf_counter() - t0
        done += per_check
        point = {"steps": done, "seconds": round(seconds, 2), **test(agent, episodes=config.TEST_EPISODES // 4)}
        curve.append(point)
        log(f"  {spec.label:17s} seed {seed}  {done:>8,} steps  {seconds:5.1f} s  edge {point['edge']:6.1%}  "
            f"fell {point['fell']:6.1%}  mean {point['mean_return']:6.1f}  worst 25% {point['cvar25']:6.1f}")
    return agent, curve

