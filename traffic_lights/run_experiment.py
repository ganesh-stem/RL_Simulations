"""Run a traffic light with reinforcement learning, and compare it with a fixed timer and a queue rule (both tuned)
on the same traffic.

    python run_experiment.py                  # 3 seeds (about 20 minutes with the video)
    python run_experiment.py --quick          # a smaller budget, 1 seed
    python run_experiment.py --replay-only    # only redraw the GIF and video from the saved model

Writes results/results.json, results/*.png, models/lights.fvrl (the best seed), media/preview.gif,
media/intersection.png and media/intersection.mp4 (full HD).
"""
import argparse
import json
import os

import fosvirta as fv

from traffic import config as C
from traffic import plots, record
from traffic.evaluate import run_episodes
from traffic.training import train

HERE = os.path.dirname(os.path.abspath(__file__))
LEARNED = "Learned (PPO)"
VIDEO_SEED = 2026
FINAL_SEED = 31337             # traffic for the final comparison: never used in training or tuning


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the training budget by this")
    ap.add_argument("--quick", action="store_true", help="--scale 0.2 --seeds 0")
    ap.add_argument("--replay-only", action="store_true", help="skip training; animate the saved model")
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.scale, args.seeds = 0.2, [0]
    return args


def path(*parts):
    p = os.path.join(HERE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def main():
    args = parse()
    model = path("models", "lights.fvrl")
    if not args.replay_only:
        results, best = {}, None
        for seed in args.seeds:
            agent, curve = train(seed, steps=int(C.STEPS * args.scale))
            results[str(seed)] = curve
            if best is None or curve[-1]["mean_wait"] < best[1]:
                best = (agent, curve[-1]["mean_wait"])
        best[0].save(model)
        agent = fv.rl.load(model)
        per_episode = {name: run_episodes(name, episodes=320, seed=FINAL_SEED)
                       for name in ("Fixed timer", "Queue rule")}
        per_episode[LEARNED] = run_episodes(agent, episodes=320, seed=FINAL_SEED)
        final = {n: {"mean_wait": float(e["mean_wait"].mean()), "passed": float(e["passed"].mean()),
                     "worst_spill": float(e["spill"].mean())} for n, e in per_episode.items()}
        print("final (320 new 10-minute episodes):", json.dumps(final, indent=1))
        with open(path("results", "results.json"), "w") as f:
            json.dump({"training": results, "final": final}, f, indent=1)
        plots.waits({n: e["mean_wait"] for n, e in per_episode.items()}, path("results", "waits.png"))
        plots.learning_curve(results, {n: final[n]["mean_wait"] for n in ("Fixed timer", "Queue rule")},
                             path("results", "learning_curve.png"))
    agent = fv.rl.load(model)
    runs = {"Fixed timer": record.run("Fixed timer", VIDEO_SEED), "Queue rule": record.run("Queue rule", VIDEO_SEED),
            LEARNED: record.run(agent, VIDEO_SEED)}
    for name, frames in runs.items():
        print(f"replay {name:14s} average wait {frames[-1].mean_wait:5.1f} s per car")
    from traffic import video
    video.still(runs, path("media", "intersection.png"), step=150)
    video.save_gif(runs, path("media", "preview.gif"))
    if not args.no_videos:
        video.save_mp4(runs, path("media", "intersection.mp4"))


if __name__ == "__main__":
    main()
