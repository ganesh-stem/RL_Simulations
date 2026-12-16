"""Building the maze environments."""
import fosvirta as fv

from . import config


def make_env(algorithm, n_envs=config.N_ENVS, map_seed=config.TRAIN_MAP_SEED, shared_map=False):
    """A batch of n_envs robots. shared_map=True puts them all in the same maze (for evaluation and replays);
    otherwise each episode gets a fresh maze, which teaches the agent to handle mazes it has not seen."""
    return fv.rl.GridNavigation(
        n_envs=n_envs,
        continuous=algorithm.continuous,
        map_seed=map_seed,
        new_map_each_episode=not shared_map,
        **config.ENV,
    )


def make_agent(algorithm, env, seed):
    return fv.rl.Agent(algorithm.name, env.observation_size, env.action_space, n_envs=env.n_envs, seed=seed,
                       **algorithm.options)
