"""Testing an agent's greedy policy over many windy episodes: which route it takes and what it costs."""
import numpy as np

from . import config
from .cliff import EDGE_ROW, WindyCliff


def run_episodes(agent, n_episodes, seed=12345):
    """Run greedy episodes (config.N_ENVS at a time) until n_episodes have ended.

    Returns per-episode arrays: return, fell (into the lava), reached, edge (took the edge route), steps."""
    env = WindyCliff(config.N_ENVS, seed=seed)
    obs = env.reset()
    ret = np.zeros(env.n)
    edge = np.zeros(env.n, bool)
    out = {k: [] for k in ("return", "fell", "reached", "edge", "steps")}
    while len(out["return"]) < n_episodes:
        obs, reward, term, trunc = env.step(agent.act(obs, explore=False))
        ret += reward
        x, y = env.pos[:, 0], env.pos[:, 1]
        # on the edge row past the start, or in the lava (only reachable from the edge row)
        edge |= ((y == EDGE_ROW) & (x >= 1) & (x <= env.w - 2)) | env.last["fell"]
        ended = term | trunc
        for i in np.flatnonzero(ended):
            out["return"].append(ret[i])
            out["fell"].append(env.last["fell"][i])
            out["reached"].append(env.last["reached"][i])
            out["edge"].append(edge[i])
            out["steps"].append(env.t[i])
        ret[ended] = 0
        edge[ended] = False
        if ended.any():
            obs = env.reset(ended)
    return {k: np.array(v[:n_episodes]) for k, v in out.items()}


def cvar(returns, q):
    """Mean of the worst q share of returns."""
    r = np.sort(returns)
    return float(r[:max(1, int(round(q * len(r))))].mean())


def test(agent, episodes=config.TEST_EPISODES, seed=12345):
    """Route share, lava falls, goals reached, mean return and the mean of the worst 25% of returns."""
    e = run_episodes(agent, episodes, seed)
    return {
        "edge": float(e["edge"].mean()),
        "fell": float(e["fell"].mean()),
        "reached": float(e["reached"].mean()),
        "mean_return": float(e["return"].mean()),
        "cvar25": cvar(e["return"], 0.25),
        "mean_steps": float(e["steps"].mean()),
        "episodes": int(len(e["return"])),
    }
