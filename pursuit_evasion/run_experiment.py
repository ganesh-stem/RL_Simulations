"""Three chasers learn, with one shared PPO policy, to catch an evader that is faster than any of them; compared with
a naive team that runs straight at it.

    python run_experiment.py                  # 3 seeds (about 8 minutes with the video)
    python run_experiment.py --quick          # a smaller budget, 1 seed
    python run_experiment.py --replay-only    # only redraw the GIF and video from the saved model

Writes results/results.json, results/*.png, models/chasers.fvrl (the best seed), media/preview.gif and
media/pursuit.mp4 (full HD).
"""
import argparse
import json
import os

import fosvirta as fv

from pursuit import config as C
from pursuit import plots, record
from pursuit.evaluate import run_episodes, test
from pursuit.training import train

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_SEED = 4242
VIDEO_EPISODES = 8


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the training budget by this")
    ap.add_argument("--quick", action="store_true", help="--scale 0.25 --seeds 0")
    ap.add_argument("--replay-only", action="store_true", help="skip training; animate the saved model")
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.scale, args.seeds = 0.25, [0]
    return args


def path(*parts):
    p = os.path.join(HERE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def train_all(seeds, scale):
    results, best = {}, None
    for seed in seeds:
        agent, curve = train(seed, steps=int(C.STEPS * scale))
        results[str(seed)] = curve
        if best is None or curve[-1]["captured"] > best[1]:
            best = (agent, curve[-1]["captured"])
    best[0].save(path("models", "chasers.fvrl"))
    return results


def main():
    args = parse()
    if not args.replay_only:
        results = train_all(args.seeds, args.scale)
        agent = fv.rl.load(path("models", "chasers.fvrl"))
        final = {plots.NAIVE: test("naive", episodes=1024, seed=99), plots.LEARNED: test(agent, episodes=1024, seed=99)}
        print("final (1,024 new episodes):", final)
        with open(path("results", "results.json"), "w") as f:
            json.dump({"training": results, "final": final}, f, indent=1)
        plots.learning_curve(results, final[plots.NAIVE], path("results", "learning_curve.png"))
        times = {}
        for team, pol in ((plots.NAIVE, "naive"), (plots.LEARNED, agent)):
            captured, steps = run_episodes(pol, episodes=1024, seed=99)
            times[team] = (captured, steps * C.DT)
        plots.capture_times(times, path("results", "capture_times.png"))
    agent = fv.rl.load(path("models", "chasers.fvrl"))
    teams = {plots.NAIVE: record.run("naive", VIDEO_SEED, VIDEO_EPISODES),
             plots.LEARNED: record.run(agent, VIDEO_SEED, VIDEO_EPISODES)}
    for team, eps in teams.items():
        print(f"replay {team:20s} caught {sum(e.captured for e in eps)} of {len(eps)}")
    from pursuit import video
    video.still(teams, path("media", "pursuit.png"), episode=0, t=45)
    video.save_gif(teams, path("media", "preview.gif"))
    if not args.no_videos:
        video.save_mp4(teams, path("media", "pursuit.mp4"))


if __name__ == "__main__":
    main()
