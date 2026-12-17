"""Building the environments and the agents."""
import fosvirta as fv

from . import config


def make_env(map_type=None, n_envs=config.N_ENVS, map_seed=config.TRAIN_MAP_SEED, shared_map=False):
    """n_envs robots in generated mazes. shared_map=True puts them all in one maze (tests and replays); otherwise
    every episode gets a fresh maze. map_type is accepted for compatibility and must be the maze."""
    env = dict(config.ENV)
    if map_type:
        env["map"] = map_type
    return fv.rl.GridNavigation(n_envs=n_envs, map_seed=map_seed, new_map_each_episode=not shared_map, **env)


def make_agent(variant, env, seed):
    return fv.rl.Agent(config.ALGORITHM, env.observation_size, env.action_space, n_envs=env.n_envs, seed=seed,
                       **variant.options)
