"""How well a trained agent crosses mazes it has never seen."""
import numpy as np

from . import config, record, theme


def evaluate(agent, algorithm, map_seeds=config.EVAL_MAP_SEEDS):
    """Greedy runs of config.N_ENVS robots in each of the given (unseen) mazes.

    Returns the share of robots that reached their goal, that crashed, and that ran out of time, and the mean number
    of steps the successful ones needed."""
    states, arrivals = [], []
    for k, seed in enumerate(map_seeds):
        rec = record.run(agent, algorithm, config.N_ENVS, map_seed=seed, reset_seed=k + 1)
        states.append(rec.states[-1])
        arrivals.extend(rec.steps_to_goal().tolist())
    final = np.concatenate(states)
    return {
        "success": float(np.mean(final == theme.REACHED)),
        "crashed": float(np.mean(final == theme.CRASHED)),
        "timed_out": float(np.mean(final == theme.TIMED_OUT)),
        "steps_to_goal": float(np.mean(arrivals)) if arrivals else None,
        "episodes": int(final.size),
    }
