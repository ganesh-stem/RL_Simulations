"""Train several reinforcement-learning algorithms on the maze task, compare them, and render their runs.

    python run_comparison.py                          # every algorithm, 3 seeds, full budgets (about an hour)
    python run_comparison.py --quick                  # a 10x smaller budget, 1 seed: a few minutes
    python run_comparison.py --algorithms PPO SAC --seeds 0 1
    python run_comparison.py --replay-only            # only redraw the GIFs and videos from saved models

Writes results/results.json, results/*.png, models/<algorithm>.fvrl (the best seed of each),
media/*.gif (short previews) and media/*.mp4 (full-HD videos over three unseen mazes).
"""
import argparse
import json
import os

import fosvirta as fv

from mazebots import animate, config, plots, record
from mazebots.training import train

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algorithms", nargs="+", default=[a.label for a in config.ALGORITHMS])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every training budget by this")
    ap.add_argument("--quick", action="store_true", help="--scale 0.1 --seeds 0")
    ap.add_argument("--replay-only", action="store_true", help="skip training; animate the saved models")
    ap.add_argument("--no-gifs", action="store_true")
    ap.add_argument("--no-videos", action="store_true", help="skip the full-HD MP4 videos (they take a few minutes)")
    ap.add_argument("--out", default=HERE, help="folder for results/, models/ and media/")
    args = ap.parse_args()
    if args.quick:
        args.scale, args.seeds = 0.1, [0]
    return args


def folders(out):
    paths = {k: os.path.join(out, k) for k in ("results", "models", "media")}
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def train_all(algorithms, seeds, scale, paths):
    results, best = {}, {}
    for algo in algorithms:
        print(f"{algo.label}: {int(algo.steps * scale):,} steps x {len(seeds)} seeds")
        results[algo.label] = {}
        for seed in seeds:
            agent, curve = train(algo, seed, steps=int(algo.steps * scale))
            results[algo.label][str(seed)] = curve
            if algo.label not in best or curve[-1]["success"] > best[algo.label][1]:
                best[algo.label] = (agent, curve[-1]["success"])
        best[algo.label][0].save(os.path.join(paths["models"], f"{algo.label}.fvrl"))
    with open(os.path.join(paths["results"], "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results


def animate_all(algorithms, paths):
    recs = []
    for algo in algorithms:
        agent = fv.rl.load(os.path.join(paths["models"], f"{algo.label}.fvrl"))
        rec = record.run(agent, algo, config.N_ENVS, map_seed=config.REPLAY_MAP_SEED, reset_seed=0)
        print(f"replay {algo.label:8s} {rec.outcome()}")
        animate.save_gif([rec], os.path.join(paths["media"], f"{algo.label.lower()}.gif"))
        recs.append(rec)
    animate.save_gif(recs, os.path.join(paths["media"], "comparison.gif"), panel_inches=3.4, every=3,
                     title="The same maze, the same robots, five algorithms")
    animate.save_still(recs, os.path.join(paths["media"], "comparison.png"), t=60, panel_inches=3.4)


def record_videos(algorithms, paths):
    """Full-HD MP4s: every algorithm on the same three unseen mazes, alone and side by side."""
    from mazebots import video          # needs ffmpeg
    scenes = [[] for _ in config.VIDEO_MAP_SEEDS]
    for algo in algorithms:
        agent = fv.rl.load(os.path.join(paths["models"], f"{algo.label}.fvrl"))
        recs = [record.run(agent, algo, config.N_ENVS, map_seed=s, reset_seed=0) for s in config.VIDEO_MAP_SEEDS]
        for scene, rec in zip(scenes, recs):
            scene.append(rec)
        video.algorithm_video(recs, os.path.join(paths["media"], f"{algo.label.lower()}.mp4"))
        print(f"video  {algo.label:8s} " + "  ".join(str(r.outcome()) for r in recs))
    video.comparison_video(scenes, os.path.join(paths["media"], "comparison.mp4"))


def main():
    args = parse()
    algorithms = [config.by_label(a) for a in args.algorithms]
    paths = folders(args.out)
    if not args.replay_only:
        results = train_all(algorithms, args.seeds, args.scale, paths)
        plots.learning_curves(results, os.path.join(paths["results"], "learning_curves.png"))
        plots.final_scores(results, os.path.join(paths["results"], "final_scores.png"))
    if not args.no_gifs:
        animate_all(algorithms, paths)
    if not args.no_videos:
        record_videos(algorithms, paths)


if __name__ == "__main__":
    main()
