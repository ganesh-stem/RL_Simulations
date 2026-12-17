"""Average waiting time per car over many 10-minute episodes, for any controller."""
import numpy as np

from . import config as C
from .controllers import FixedTimer, QueueRule
from .intersection import Intersection

HAND_WRITTEN = {"Fixed timer": FixedTimer, "Queue rule": QueueRule}


def run_episodes(policy, episodes=C.TEST_EPISODES, seed=555):
    """policy: a trained agent or a name in HAND_WRITTEN. Episodes run C.N_ENVS at a time, all the same length.
    Returns per-episode mean wait (s per car), cars through, and the longest spill-back queue."""
    waits, passed, spills = [], [], []
    rounds = int(np.ceil(episodes / C.N_ENVS))
    for r in range(rounds):
        j = Intersection(C.N_ENVS, seed=seed + r)
        ctl = HAND_WRITTEN[policy](j) if isinstance(policy, str) else policy
        obs = j.observe()
        worst = np.zeros(j.n)
        for _ in range(C.EPISODE_STEPS):
            obs, _, _, _ = j.step(ctl.act(obs, explore=False))
            worst = np.maximum(worst, j.spill.sum(1))
        waits += j.mean_wait().tolist()
        passed += j.passed.tolist()
        spills += worst.tolist()
    return {"mean_wait": np.array(waits[:episodes]), "passed": np.array(passed[:episodes]),
            "spill": np.array(spills[:episodes])}


def test(policy, episodes=C.TEST_EPISODES, seed=555):
    e = run_episodes(policy, episodes, seed)
    return {"mean_wait": float(e["mean_wait"].mean()), "passed": float(e["passed"].mean()),
            "worst_spill": float(e["spill"].mean()), "episodes": int(len(e["mean_wait"]))}
