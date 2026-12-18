"""Train a lateral flight controller and export deterministic challenge runs."""
import json
from pathlib import Path

import fosvirta as fv
import numpy as np

ROOT = Path(__file__).parent
N, GATES = 128, 24


def courses(seed, ticks, gust):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-.77, .77, (GATES, N))
    wind = rng.uniform(-gust, gust, centers.shape)
    return np.repeat(centers, ticks, axis=0), np.repeat(wind, ticks, axis=0)


def fly(agent, seed, ticks, gust, training=False):
    targets, winds = courses(seed, ticks, gust)
    x, v = np.zeros((2, N))
    frames, hits = [], np.zeros(N, int)

    def observe(i):
        return np.column_stack((targets[i] - x, v * 8, winds[i] * 100,
                                np.full(N, (ticks - i % ticks) / 16))).astype(np.float32)

    obs = observe(0)
    for i, (target, wind) in enumerate(zip(targets, winds)):
        thrust = agent.act(obs, explore=training).reshape(N).astype(int) - 1
        v = np.clip(.88 * v + .025 * thrust + wind, -.15, .15)
        x = np.clip(x + v, -1, 1)
        v[abs(x) == 1] = 0
        error = abs(target - x)
        gate = (i + 1) % ticks == 0
        hits += gate & (error <= .18)
        end = i + 1 == len(targets)
        nxt = observe(0 if end else i + 1)
        if training:
            reward = -.35 * error - .25 * abs(v) + gate * (1.5 * (error <= .18) - error)
            agent.observe(reward.astype(np.float32), nxt, np.full(N, end), np.zeros(N, bool))
        else:
            frames.append(np.stack([x, v, thrust], axis=1))
        obs = nxt
    return hits, targets[::ticks], winds[::ticks], np.array(frames)



def main():
    races = [dict(name=name, ticks=ticks, gust=gust, means={}, courses=[])
             for name, ticks, gust in [('Dusk', 16, .002), ('Surge', 12, .005), ('Tempest', 8, .008)]]
    for algo in ['dqn', 'a2c', 'ppo']:
        opts = dict(learning_starts=4096) if algo == 'dqn' else dict(
            n_steps=16 if algo == 'a2c' else 64, epochs=4, minibatch_size=512)
        agent = fv.rl.Agent(algo, 4, fv.rl.Discrete(3), n_envs=N, hidden=[32, 32],
                            lr=.001, seed=7, **opts)
        for epoch in range(20):
            scores, *_ = fly(agent, epoch, [16, 12, 8][epoch % 3], .008, True)
            print(algo, epoch, scores.mean(), flush=True)
        model = str(ROOT / (algo + '.fvrl'))
        agent.save(model)
        pilot = fv.rl.load(model)
        for race in races:
            scores, centers, wind, frames = fly(pilot, 2026, race['ticks'], race['gust'])
            print(race['name'], scores.mean(), scores[:3], flush=True)
            race['means'][algo] = float(scores.mean())
            for j in range(3):
                if len(race['courses']) <= j:
                    race['courses'].append(dict(gates=centers[:, j].tolist(), wind=wind[:, j].tolist()))
                race['courses'][j][algo] = frames[:, j, 0].tolist()
    (ROOT / 'runs.js').write_text('const races=' + json.dumps(races) + ';\n')


if __name__ == '__main__':
    main()
