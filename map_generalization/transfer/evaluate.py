"""Testing an agent on unseen maps of every type."""
import numpy as np

from . import config, record, theme


def test(agent, map_type, map_seeds=config.TEST_MAP_SEEDS):
    """Greedy runs of 16 robots on each unseen map of `map_type`: the share that reached the goal, crashed, or
    ran out of time."""
    final = np.concatenate([record.run(agent, map_type, s, reset_seed=k + 1).states[-1]
                            for k, s in enumerate(map_seeds)])
    return {
        "success": float(np.mean(final == theme.REACHED)),
        "crashed": float(np.mean(final == theme.CRASHED)),
        "timed_out": float(np.mean(final == theme.TIMED_OUT)),
        "episodes": int(final.size),
    }


def test_all(agent):
    """{map type: test results} over every map type."""
    return {m: test(agent, m) for m in config.MAP_TYPES}
