"""Building the environments and the agent."""
import fosvirta as fv

from . import config


def make_env(map_type, n_envs=config.N_ENVS, map_seed=config.TRAIN_MAP_SEED, shared_map=False):
    """n_envs robots on generated maps of one type. shared_map=True puts them all on one map (for tests and
    replays); otherwise every episode gets a fresh map."""
    return fv.rl.GridNavigation(n_envs=n_envs, map=map_type, map_seed=map_seed,
                                new_map_each_episode=not shared_map, **config.ENV)


def make_agent(env, seed):
    return fv.rl.Agent(config.ALGORITHM, env.observation_size, env.action_space, n_envs=env.n_envs, seed=seed)
